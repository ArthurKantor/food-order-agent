"""Pydantic schemas for a fast-food ordering agent — dynamically generated from menu.yaml."""

import sys
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, Union, get_args, get_origin

import yaml
from pydantic import BaseModel, Field, create_model, model_validator

# ── Reusable size enums (mapped by the YAML generator) ────────────────────────


class SmallMediumLargeSize(StrEnum):
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"


class RegularLargeSize(StrEnum):
    REGULAR = "regular"
    LARGE = "large"


# ── Base order model with subclass auto-registration ──────────────────────────


class MenuItemBase(BaseModel):
    """Base for all per-item order models.

    Each concrete subclass is automatically entered into ``_registry`` (keyed
    by the string value of its ``item_id`` default) by ``__pydantic_init_subclass__``,
    which Pydantic calls *after* ``model_fields`` has been fully populated.
    """

    _registry: ClassVar[dict[str, type["MenuItemBase"]]] = {}

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        id_field = cls.model_fields.get("item_id")
        if id_field is not None and not id_field.is_required():
            item_id = id_field.default
            if isinstance(item_id, StrEnum):
                MenuItemBase._registry[str(item_id)] = cls


# ── Dynamic menu generation from menu.yaml ────────────────────────────────────

_KNOWN_SIZE_ENUMS: dict[frozenset, type[StrEnum]] = {
    frozenset(["small", "medium", "large"]): SmallMediumLargeSize,
    frozenset(["regular", "large"]): RegularLargeSize,
}


def _to_pascal(snake: str) -> str:
    return "".join(w.capitalize() for w in snake.split("_"))


def _generate_menu() -> dict[str, Any]:
    """Parse menu.yaml and return a namespace dict of all generated types and tables."""
    yaml_path = Path(__file__).parents[2] / "menu.yaml"
    with yaml_path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)

    items: list[dict] = data["menu"]

    # Dynamically create MenuItemId StrEnum from YAML item IDs
    MenuItemId = StrEnum(
        "MenuItemId", {item["id"].upper(): item["id"] for item in items}
    )

    base_prices: dict = {}
    item_size_modifiers: dict = {}
    item_names: dict = {}
    extra_prices: dict = {}
    order_classes: list = []
    ns: dict[str, Any] = {"MenuItemId": MenuItemId}

    for item_def in items:
        item_id_val = MenuItemId(item_def["id"])
        base_price = float(item_def["base_price"])
        options_def: dict = item_def.get("options", {})
        extras_def: list = item_def.get("extras", [])

        base_prices[item_id_val] = base_price
        item_names[item_id_val] = item_def["name"]
        item_size_modifiers[item_id_val] = (
            {k: float(v) for k, v in options_def["size"]["price_modifier"].items()}
            if "size" in options_def
            else {}
        )
        for extra in extras_def:
            extra_prices[extra["id"]] = float(extra["price"])

        # ── Build per-item Options model ───────────────────────────────────────
        opts_fields: dict[str, Any] = {}
        opts_has_required = False
        for opt_name, opt_def in options_def.items():
            choices: list[str] = opt_def["choices"]
            default = opt_def.get("default")
            size_enum = (
                _KNOWN_SIZE_ENUMS.get(frozenset(choices))
                if opt_name == "size"
                else None
            )
            if size_enum is not None:
                field_type: Any = size_enum
                field_default: Any = size_enum(default) if default else ...
            else:
                field_type = Literal[tuple(choices)]
                field_default = default if default is not None else ...
            if field_default is ...:
                opts_has_required = True
            opts_fields[opt_name] = (field_type, field_default)

        pascal = _to_pascal(item_def["id"])
        opts_cls = create_model(f"{pascal}Options", **opts_fields)

        # ── Build per-item Order model ─────────────────────────────────────────
        if extras_def:
            extra_ids = tuple(e["id"] for e in extras_def)
            extras_field: Any = (list[Literal[extra_ids]], Field(default_factory=list))
        else:
            extras_field = (
                Annotated[list[str], Field(max_length=0)],
                Field(default_factory=list),
            )

        order_cls = create_model(
            f"{pascal}Order",
            __base__=MenuItemBase,
            item_id=(Literal[item_id_val], item_id_val),
            quantity=(Annotated[int, Field(ge=1)], 1),
            options=(
                (opts_cls, ...)
                if opts_has_required
                else (opts_cls, Field(default_factory=opts_cls))
            ),
            extras=extras_field,
        )
        order_classes.append(order_cls)
        ns[f"{pascal}Options"] = opts_cls
        ns[f"{pascal}Order"] = order_cls

    union_type = Union[tuple(order_classes)]
    ns.update(
        BASE_PRICES=base_prices,
        ITEM_SIZE_MODIFIERS=item_size_modifiers,
        ITEM_NAMES=item_names,
        EXTRA_PRICES=extra_prices,
        OrderItem=Annotated[union_type, Field(discriminator="item_id")],
    )
    return ns


# Populate module globals: MenuItemId, *Options, *Order, OrderItem, and all price tables
globals().update(_generate_menu())


def build_menu_section() -> str:
    """Generate the '## Menu & valid field values' system-prompt section from the schema.

    Inspects each item's Options and Order Pydantic models to extract choices,
    defaults (marked *), required fields, and extra prices — so this section
    stays in sync automatically when the schema changes.
    """

    def _fmt_price(p: float) -> str:
        return f"${int(p)}" if p == int(p) else f"${p:.2f}"

    def _choices_from_annotation(ann: Any) -> list[str]:
        origin = get_origin(ann)
        if origin is Literal:
            return [str(a) for a in get_args(ann)]
        if isinstance(ann, type) and issubclass(ann, StrEnum):
            return [str(v) for v in ann]
        return []

    def _extras_for_order(order_cls: type[BaseModel]) -> list[str]:
        field = order_cls.model_fields.get("extras")
        if field is None:
            return []
        args = get_args(field.annotation)
        if not args:
            return []
        return _choices_from_annotation(args[0])

    pad = max(len(str(item_id)) for item_id in MenuItemId) + 1
    lines: list[str] = ["## Menu & valid field values (default marked with *)\n"]

    for item_id in MenuItemId:
        order_cls = MenuItemBase._registry[str(item_id)]
        opts_cls: type[BaseModel] = order_cls.model_fields["options"].annotation
        base = BASE_PRICES[item_id]
        size_mods = ITEM_SIZE_MODIFIERS[item_id]
        parts: list[str] = []

        for field_name, field_info in opts_cls.model_fields.items():
            choices = _choices_from_annotation(field_info.annotation)
            if not choices:
                continue
            required = field_info.is_required()
            default_val = None if required else str(field_info.default)

            if field_name == "size":
                size_parts = []
                for c in choices:
                    price = base + size_mods.get(c, 0.0)
                    marker = "*" if c == default_val else ""
                    size_parts.append(f"{marker}{c}({_fmt_price(price)})")
                parts.append(f"size: {' / '.join(size_parts)}")
            elif required:
                parts.append(f"[REQUIRED] {field_name}: {'/'.join(choices)}")
            else:
                labeled = [f"*{c}" if c == default_val else c for c in choices]
                parts.append(f"{field_name}: {'/'.join(labeled)}")

        extras = _extras_for_order(order_cls)
        if extras:
            extra_strs = [
                f"{e}(+{_fmt_price(EXTRA_PRICES.get(e, 0.0))})" for e in extras
            ]
            parts.append(f"extras: {', '.join(extra_strs)}")

        lines.append(f"item_id: {str(item_id):<{pad}}— {' | '.join(parts)}")

    return "\n".join(lines)


# Log the generated menu to stderr at import time so operators can verify the schema
print(build_menu_section(), file=sys.stderr)


def compute_item_price(item: Any) -> float:
    """Return the total price for a single order line (quantity × unit price)."""
    base = BASE_PRICES[item.item_id]
    size_mod = ITEM_SIZE_MODIFIERS[item.item_id].get(item.options.size.value, 0.0)
    extras_total = sum(EXTRA_PRICES.get(e, 0.0) for e in item.extras)
    unit = base + size_mod + extras_total
    return unit * item.quantity


# ── Full order (matches submit_order MCP tool inputSchema) ────────────────────


class Order(BaseModel):
    """Complete customer order matching the submit_order MCP tool input."""

    items: Annotated[list[OrderItem], Field(min_length=1)]
    special_instructions: str = ""

    @model_validator(mode="after")
    def _validate_order(self) -> "Order":
        for item in self.items:
            if len(item.extras) != len(set(item.extras)):
                raise ValueError(
                    f"Duplicate extras found on {item.item_id}: {item.extras}"
                )
        return self

    @property
    def total_price(self) -> float:
        return sum(compute_item_price(i) for i in self.items)

    def order_summary(self) -> str:
        lines: list[str] = []
        for item in self.items:
            price = compute_item_price(item)
            # Build option details (skip 'size' since it's shown in the header)
            opts = item.options.model_dump()
            size = opts.pop("size", None)
            size_str = f" ({size})" if size else ""
            detail_parts = [f"{k}: {v}" for k, v in opts.items()]
            if item.extras:
                detail_parts.append(f"extras: {', '.join(item.extras)}")
            detail_str = f" — {', '.join(detail_parts)}" if detail_parts else ""
            name = ITEM_NAMES[item.item_id]
            lines.append(
                f"  {item.quantity}× {name}{size_str}{detail_str}: ${price:.2f}"
            )
        lines.append(f"  TOTAL: ${self.total_price:.2f}")
        return "\n".join(lines)


# ── MCP submit_order tool output schemas ───────────────────────────────────────


class SubmitOrderSuccess(BaseModel):
    """Successful response from the submit_order MCP tool."""

    success: Literal[True]
    order_id: str = Field(description="Unique order identifier, e.g. 'ORD-12345'")
    total: float = Field(ge=0, description="Final charged total in USD")
    estimated_time: str = Field(
        description="Estimated preparation time, e.g. '15-20 minutes'"
    )


class SubmitOrderFailure(BaseModel):
    """Failure response from the submit_order MCP tool."""

    success: Literal[False]
    error: str = Field(description="Human-readable reason the order was rejected")


SubmitOrderResult = Annotated[
    Union[SubmitOrderSuccess, SubmitOrderFailure],
    Field(discriminator="success"),
]
