import pyarrow as pa

SCHEMA_VERSION = 1

EVENT_TYPES = frozenset({
    "view",
    "add_to_cart",
    "purchase",
    "impression",
    "recommendation_click",
})

PRODUCT_SCHEMA = pa.schema([
    pa.field("item_id", pa.string(), nullable=False),
    pa.field("name", pa.string(), nullable=False),
    pa.field("description", pa.string(), nullable=False),
    pa.field("category", pa.string()),
    pa.field("attributes", pa.string()),
    pa.field("price", pa.string()),
    pa.field("active", pa.bool_(), nullable=False),
    pa.field("updated_at", pa.timestamp("us", tz="UTC")),
])

EVENT_SCHEMA = pa.schema([
    pa.field("event_id", pa.string(), nullable=False),
    pa.field("subject_id", pa.string()),
    pa.field("item_id", pa.string(), nullable=False),
    pa.field("event_type", pa.string(), nullable=False),
    pa.field("occurred_at", pa.timestamp("us", tz="UTC"), nullable=False),
    pa.field("quantity", pa.int64(), nullable=False),
    pa.field("basket_id", pa.string()),
    pa.field("request_id", pa.string()),
    pa.field("placement", pa.string()),
])