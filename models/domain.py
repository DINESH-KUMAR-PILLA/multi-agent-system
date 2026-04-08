"""
Core domain objects.  These are plain dataclasses — no ORM, no validation magic.
They are constructed from dicts returned by the repo layer.
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Property:
    id: str
    title: str
    address: str
    city: str
    postcode: str
    type: str
    bedrooms: int
    bathrooms: int
    price_pcm: int      # pence — avoids float comparison bugs
    price_sale: Optional[int]
    is_for_sale: bool
    is_for_rent: bool
    description: str
    features: list[str]
    status: str

    @property
    def price_pcm_display(self) -> str:
        return f"£{self.price_pcm // 100:,}/month"

    @property
    def price_sale_display(self) -> str:
        if self.price_sale is None:
            return "Not for sale"
        return f"£{self.price_sale // 100:,}"

    @classmethod
    def from_dict(cls, d: dict) -> "Property":
        return cls(
            id=d["id"],
            title=d["title"],
            address=d["address"],
            city=d["city"],
            postcode=d["postcode"],
            type=d["type"],
            bedrooms=d["bedrooms"],
            bathrooms=d["bathrooms"],
            price_pcm=d["price_pcm"],
            price_sale=d.get("price_sale"),
            is_for_sale=bool(d.get("is_for_sale", False)),
            is_for_rent=bool(d.get("is_for_rent", True)),
            description=d.get("description", ""),
            features=d.get("features", []),
            status=d.get("status", "available"),
        )

    def to_summary(self) -> str:
        parts = [
            f"[{self.id}] {self.title}",
            f"  {self.address}, {self.city} {self.postcode}",
            f"  {self.bedrooms} bed · {self.bathrooms} bath · {self.type}",
        ]
        if self.is_for_rent:
            parts.append(f"  Rent: {self.price_pcm_display}")
        if self.is_for_sale:
            parts.append(f"  Sale: {self.price_sale_display}")
        if self.features:
            parts.append(f"  Features: {', '.join(self.features)}")
        return "\n".join(parts)


@dataclass
class Booking:
    id: str
    property_id: str
    user_id: str
    status: str
    viewing_date: str
    viewing_time: str
    notes: Optional[str]
    confirmed_at: Optional[str]
    cancelled_at: Optional[str]
    cancellation_reason: Optional[str] = None

    @classmethod
    def from_dict(cls, d: dict) -> "Booking":
        return cls(
            id=d["id"],
            property_id=d["property_id"],
            user_id=d["user_id"],
            status=d["status"],
            viewing_date=d["viewing_date"],
            viewing_time=d["viewing_time"],
            notes=d.get("notes"),
            confirmed_at=d.get("confirmed_at"),
            cancelled_at=d.get("cancelled_at"),
            cancellation_reason=d.get("cancellation_reason"),
        )


@dataclass
class UserProfile:
    user_id: str
    name: str
    email: str
    preferred_cities: list[str] = field(default_factory=list)
    preferred_type: Optional[str] = None
    min_bedrooms: Optional[int] = None
    max_budget_pcm: Optional[int] = None
    max_budget_sale: Optional[int] = None
    lifestyle_tags: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> "UserProfile":
        return cls(
            user_id=d["user_id"],
            name=d["name"],
            email=d["email"],
            preferred_cities=d.get("preferred_cities", []),
            preferred_type=d.get("preferred_type"),
            min_bedrooms=d.get("min_bedrooms"),
            max_budget_pcm=d.get("max_budget_pcm"),
            max_budget_sale=d.get("max_budget_sale"),
            lifestyle_tags=d.get("lifestyle_tags", []),
        )
