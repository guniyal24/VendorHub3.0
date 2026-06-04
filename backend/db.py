from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional

from motor.motor_asyncio import AsyncIOMotorClient  # type: ignore[import]

from .config import Settings


class Store:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.client: Optional[AsyncIOMotorClient] = None
        self.db = None
        self.connection_error = ""
        self.memory_jobs: Dict[str, Dict[str, Any]] = {}
        self.memory_vendors: Dict[str, Dict[str, Any]] = {}

    @property
    def using_mongo(self) -> bool:
        return self.db is not None

    async def connect(self) -> None:
        if not self.settings.mongodb_uri:
            self.connection_error = "MongoDB is not configured."
            if self.settings.app_env.lower() == "production":
                raise RuntimeError(self.connection_error)
            return
        # Try two connection strategies: strict TLS first, then with relaxed TLS
        # (useful for sandbox/dev environments with restrictive SSL stacks)
        connection_attempts = [
            # Attempt 1: standard connection
            {"serverSelectionTimeoutMS": 8000, "connectTimeoutMS": 8000, "socketTimeoutMS": 20000},
            # Attempt 2: explicit TLS with tlsAllowInvalidCertificates for dev envs
            {"serverSelectionTimeoutMS": 8000, "connectTimeoutMS": 8000, "socketTimeoutMS": 20000,
             "tlsAllowInvalidCertificates": True},
        ]
        last_exc: Optional[Exception] = None
        for kwargs in connection_attempts:
            try:
                client = AsyncIOMotorClient(self.settings.mongodb_uri, **kwargs)
                db = client[self.settings.mongodb_db]
                await db.command("ping")
                # Success — store the working client
                self.client = client
                self.db = db
                await self.db.jobs.create_index("jobId", unique=True)
                await self.db.vendor_profiles.create_index("id", unique=True)
                await self.db.vendor_profiles.create_index("aliases")
                await self.db.vendor_profiles.create_index("domain")
                await self.db.vendor_profiles.create_index("canonicalName")
                self.connection_error = ""
                return
            except Exception as exc:
                last_exc = exc
                try:
                    client.close()
                except Exception:
                    pass

        # All attempts failed
        self.client = None
        self.db = None
        self.connection_error = mongo_error_message(last_exc, self.settings.mongodb_uri)
        if self.settings.app_env.lower() == "production":
            raise RuntimeError(self.connection_error) from last_exc

    async def close(self) -> None:
        if self.client:
            self.client.close()

    async def save_job(self, job: Dict[str, Any]) -> None:
        self.memory_jobs[job["jobId"]] = job
        if self.db is not None:
            try:
                await self.db.jobs.update_one({"jobId": job["jobId"]}, {"$set": job}, upsert=True)
            except Exception as exc:
                self.connection_error = str(exc)

    async def update_job(self, job_id: str, update: Dict[str, Any]) -> None:
        existing = await self.get_job(job_id) or {"jobId": job_id}
        existing.update(update)
        self.memory_jobs[job_id] = existing
        if self.db is not None:
            try:
                await self.db.jobs.update_one({"jobId": job_id}, {"$set": existing}, upsert=True)
            except Exception as exc:
                self.connection_error = str(exc)

    async def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        if self.db is not None:
            try:
                doc = await self.db.jobs.find_one({"jobId": job_id}, {"_id": 0})
                if doc:
                    return doc
            except Exception as exc:
                self.connection_error = str(exc)
        return self.memory_jobs.get(job_id)

    async def get_vendor(self, vendor_id: str) -> Optional[Dict[str, Any]]:
        if self.db is not None:
            try:
                doc = await self.db.vendor_profiles.find_one(
                    {"$or": [{"id": vendor_id}, {"aliases": vendor_id}]},
                    {"_id": 0},
                )
                if doc:
                    return doc
            except Exception as exc:
                self.connection_error = str(exc)
        if vendor_id in self.memory_vendors:
            return self.memory_vendors[vendor_id]
        for profile in self.memory_vendors.values():
            if vendor_id in profile.get("aliases", []):
                return profile
        return None

    async def save_vendor(self, profile: Dict[str, Any]) -> None:
        self.memory_vendors[profile["id"]] = profile
        for alias in profile.get("aliases", []):
            self.memory_vendors.setdefault(alias, profile)
        if self.db is not None:
            try:
                await self.db.vendor_profiles.update_one({"id": profile["id"]}, {"$set": profile}, upsert=True)
            except Exception as exc:
                self.connection_error = str(exc)

    async def list_vendors(self, ids: Iterable[str]) -> List[Dict[str, Any]]:
        profiles: List[Dict[str, Any]] = []
        seen = set()
        for vendor_id in ids:
            profile = await self.get_vendor(vendor_id)
            if profile and profile["id"] not in seen:
                seen.add(profile["id"])
                profiles.append(profile)
        return profiles


store: Optional[Store] = None


def mongo_error_message(exc: Exception, uri: str) -> str:
    """Return a helpful MongoDB error without leaking credentials."""
    message = str(exc).replace(uri, "<mongodb-uri>")
    message = re.sub(r"mongodb(\+srv)?://[^@\s]+@", r"mongodb\1://***@", message)
    first_line = re.split(r"\n|, Timeout:", message, maxsplit=1)[0].strip()
    if len(first_line) > 700:
        first_line = first_line[:697] + "..."
    return (
        "MongoDB connection failed. "
        "Check MONGODB_URI, Atlas network access, and TLS support. "
        f"Driver error: {type(exc).__name__}: {first_line}"
    )


def init_store(settings: Settings) -> Store:
    global store
    store = Store(settings)
    return store


def get_store() -> Store:
    if store is None:
        raise RuntimeError("Store has not been initialised")
    return store
