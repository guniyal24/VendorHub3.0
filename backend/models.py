from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class SearchFilters(BaseModel):
    query: str
    country: Optional[str] = None
    industry: Optional[str] = None


class QueryPlan(BaseModel):
    originalQuery: str
    refinedQuery: str
    targetMarket: Optional[str] = None
    intent: str = "Find relevant suppliers"
    productTerms: List[str] = Field(default_factory=list)
    productSynonyms: List[str] = Field(default_factory=list)
    knownOems: List[str] = Field(default_factory=list)  # Fix 2.2 — well-known global OEM/brand names
    searchQueries: List[str] = Field(default_factory=list)
    capacitySpec: Optional[str] = None
    industryExpansion: List[str] = Field(default_factory=list)
    excludeIndustries: List[str] = Field(default_factory=list)
    # Advanced search metadata
    intentExtracted: bool = False
    totalSearchResults: int = 0
    filteredSearchResults: int = 0
    topRankedResults: int = 0
    algorithmVersion: str = "v2-smart"


class Source(BaseModel):
    url: str
    tier: Literal["high", "medium-high", "medium", "low"] = "low"
    label: str = "Unknown Source"
    trustWeight: float = 0.3
    fetchedAt: str
    sourceQuery: Optional[str] = None


class SupplierCandidate(BaseModel):
    id: str
    canonicalName: str
    domain: str = ""
    marketplaceUrl: Optional[str] = None  # Direct product page on IndiaMart/TradeIndia etc.
    productPageUrl: Optional[str] = None  # Best product page URL found
    country: Optional[str] = None
    location: Optional[str] = None
    description: Optional[str] = None
    productFit: Optional[str] = None
    confidence: int = 50
    relevanceIssue: Optional[str] = None  # Flag capacity/industry mismatch
    sources: List[Source] = Field(default_factory=list)


class Claim(BaseModel):
    field: str
    value: str
    sourceUrl: str
    sourceLabel: str
    confidence: Literal["verified", "likely", "unverified"] = "unverified"
    agreementCount: int = 1
    totalSources: int = 1


class ScrapedPage(BaseModel):
    url: str
    content: str
    fetchedAt: str
    pageType: Literal["official", "marketplace", "review", "government", "news", "evidence"] = "evidence"


class Review(BaseModel):
    platform: str
    rating: Optional[float] = None
    text: Optional[str] = None
    url: str
    date: Optional[str] = None


class VendorProfile(BaseModel):
    id: str
    aliases: List[str] = Field(default_factory=list)
    canonicalName: str
    domain: str = ""
    marketplaceUrl: Optional[str] = None
    productPageUrl: Optional[str] = None
    country: Optional[str] = None
    location: Optional[str] = None
    description: Optional[str] = None
    productFit: Optional[str] = None
    sources: List[Source] = Field(default_factory=list)
    scrapedPages: List[ScrapedPage] = Field(default_factory=list)
    claims: List[Claim] = Field(default_factory=list)
    reviews: List[Review] = Field(default_factory=list)
    certifications: List[str] = Field(default_factory=list)
    contactInfo: Dict[str, str] = Field(default_factory=dict)
    employeeCount: Optional[str] = None
    annualRevenue: Optional[str] = None
    foundedYear: Optional[int] = None
    yearsInBusiness: Optional[int] = None
    trustScore: Optional[int] = None
    scoreBreakdown: Dict[str, int] = Field(default_factory=dict)
    allProducts: List[str] = Field(default_factory=list)  # All products this vendor sells
    updatedAt: int
    analysisQuery: Optional[str] = None


class DiscoveryStartResponse(BaseModel):
    jobId: str
    status: str
    message: str


class AnalyzeRequest(BaseModel):
    supplier: SupplierCandidate
    query: str = ""


class AnalyzeBulkRequest(BaseModel):
    suppliers: List[SupplierCandidate]
    query: str = ""


class DetailsRequest(BaseModel):
    query: str = ""


class AskRequest(BaseModel):
    query: str = ""
    question: str


class RankRequest(BaseModel):
    vendorIds: List[str]
    query: str = ""
    objective: str = "overall best fit"
    topN: int = 5


class VendorSpecField(BaseModel):
    """A single field in the VendorSpec with source provenance and confidence."""
    value: Optional[str] = None
    sourceUrl: Optional[str] = None
    confidence: Literal["verified", "likely", "unverified", "not_found"] = "not_found"


class VendorSpec(BaseModel):
    """
    Issue 3 Fix - Schema-enforced structured vendor specification.
    Mirrors the gold-standard examples (McNally Bharat, Synergy Global Engineering).
    Each field carries value + sourceUrl + confidence for transparent provenance.
    """
    # Company Overview
    companyName: Optional[str] = None
    companyType: Optional[str] = None          # e.g. "Public Ltd", "Private Ltd", "MNC"
    foundedYear: Optional[str] = None
    yearsInBusiness: Optional[str] = None
    headOffice: Optional[str] = None
    manufacturingLocations: List[str] = Field(default_factory=list)
    employeeCount: Optional[str] = None
    annualRevenue: Optional[str] = None
    marketFocus: List[str] = Field(default_factory=list)  # e.g. ["Steel", "Cement", "Mining"]

    # Product Match
    productName: Optional[str] = None          # exact product type they make
    productModels: List[str] = Field(default_factory=list)
    productDescription: Optional[str] = None
    capacityRange: Optional[str] = None        # e.g. "10 TPH to 500 TPH"
    maxLiftHeight: Optional[str] = None
    maxConveyingLength: Optional[str] = None

    # Technical Specifications
    driveType: Optional[str] = None            # e.g. "Electric Motor + Gearbox"
    powerRange: Optional[str] = None           # e.g. "7.5 kW to 75 kW"
    beltChainSpeed: Optional[str] = None
    bucketSize: Optional[str] = None
    bucketMaterial: Optional[str] = None
    casing: Optional[str] = None              # e.g. "MS / SS / GI"
    inclination: Optional[str] = None
    temperatureRange: Optional[str] = None
    customizable: Optional[str] = None        # Yes / No / On request

    # Quality & Safety
    certifications: List[str] = Field(default_factory=list)
    qualityStandards: List[str] = Field(default_factory=list)
    safetyFeatures: List[str] = Field(default_factory=list)

    # Business Info
    clientsServed: List[str] = Field(default_factory=list)
    exportCountries: List[str] = Field(default_factory=list)
    minOrderQty: Optional[str] = None
    leadTime: Optional[str] = None
    warrantyPeriod: Optional[str] = None

    # Contact
    contactEmail: Optional[str] = None
    contactPhone: Optional[str] = None
    website: Optional[str] = None

    # Metadata
    dataQuality: Optional[str] = None         # e.g. "High - 3 sources corroborated"
    missingFields: List[str] = Field(default_factory=list)
    sourcesUsed: List[str] = Field(default_factory=list)


JsonDict = Dict[str, Any]
