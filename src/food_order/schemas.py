"""Pydantic schemas for a fast-food ordering agent with full menu validation."""

from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, Union, get_args, get_origin

import yaml
from pydantic import BaseModel, Field, create_model, model_serializer, model_validator


class SmallMediumLargeSize(StrEnum):
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"


class RegularLargeSize(StrEnum):
    REGULAR = "regular"
    LARGE = "large"


class MenuItemBase(BaseModel):
    """Base for all dynamically generated per-item order models."""

    item_id: str
    name: str
    quantity: Annotated[int, Field(ge=1)] = 1


class OrderBase(BaseModel):
    """Base for the dynamically generated full-order model bound to a Menu."""

    _menu: ClassVar["Menu"]

    special_instructions: str | None = None

    @model_validator(mode="after")
    def _validate_order(self) -> "OrderBase":
        for item in self.items:
            if len(item.extras) != len(set(item.extras)):
                raise ValueError(
                    f"Duplicate extras found on {item.item_id}: {item.extras}"
                )
        return self

    @property
    def total_price(self) -> float:
        return sum(type(self)._menu.compute_item_price(item) for item in self.items)

    def order_summary(self) -> str:
        lines: list[str] = []
        for item in self.items:
            price = type(self)._menu.compute_item_price(item)
            opts = item.options.model_dump()
            size = opts.pop("size", None)
            size_str = f" ({size})" if size else ""
            detail_parts = [f"{key}: {value}" for key, value in opts.items()]
            if item.extras:
                detail_parts.append(f"extras: {', '.join(item.extras)}")
            detail_str = f" — {', '.join(detail_parts)}" if detail_parts else ""
            lines.append(
                f"  {item.quantity}× {item.name}{size_str}{detail_str}: ${price:.2f}"
            )
        lines.append(f"  TOTAL: ${self.total_price:.2f}")
        return "\n".join(lines)


class Menu:
    """Factory and registry for the menu models defined in ``menu.yaml``."""

    MENU_PATH = Path(__file__).resolve().parents[2] / "menu.yaml"

    def __init__(self, yaml_path: Path | None = None) -> None:
        self.yaml_path = yaml_path or self.MENU_PATH
        payload = yaml.safe_load(self.yaml_path.read_text(encoding="utf-8")) or {}
        menu_items = payload.get("menu")
        if not isinstance(menu_items, list) or not menu_items:
            raise ValueError("menu.yaml must define a non-empty 'menu' list")

        self._menu_items = menu_items
        self._option_models: dict[str, type[BaseModel]] = {}
        self._order_models: dict[str, type[MenuItemBase]] = {}
        self._order_item_type: Any = None
        self._order_type: type[OrderBase]

        self.base_prices: dict[str, float] = {}
        self.item_size_modifiers: dict[str, dict[str, float]] = {}
        self.extra_prices: dict[str, float] = {}

        self._build_models()

    def _build_models(self) -> None:
        seen_item_ids: set[str] = set()
        for item in self._menu_items:
            item_id = item["id"]
            if item_id in seen_item_ids:
                raise ValueError(f"Duplicate menu item id: {item_id}")
            seen_item_ids.add(item_id)

            self.base_prices[item_id] = float(item["base_price"])
            options_model = self._build_options_model(item)
            order_model = self._build_order_model(item, options_model)
            self._option_models[item_id] = options_model
            self._order_models[item_id] = order_model

        self._order_item_type = self._build_order_item_type(
            tuple(self._order_models.values())
        )
        self._order_type = self._build_order_type()

    def order_item_type(self) -> Any:
        return self._order_item_type

    def order_type(self) -> type[OrderBase]:
        return self._order_type

    def options_model(self, item_id: str) -> type[BaseModel]:
        return self._option_models[item_id]

    def order_model(self, item_id: str) -> type[MenuItemBase]:
        return self._order_models[item_id]

    def compute_item_price(self, item: Any) -> float:
        size = getattr(item.options, "size", None)
        if isinstance(size, StrEnum):
            size_key = size.value
        elif size is None:
            size_key = None
        else:
            size_key = str(size)

        base = self.base_prices[item.item_id]
        size_mod = self.item_size_modifiers.get(item.item_id, {}).get(
            size_key or "", 0.0
        )
        extras_total = sum(self.extra_prices.get(extra, 0.0) for extra in item.extras)
        return (base + size_mod + extras_total) * item.quantity

    def menu_board(self) -> str:
        pad = max(len(item["id"]) for item in self._menu_items) + 1
        lines: list[str] = ["## Menu & valid field values (default marked with *)\n"]

        for item in self._menu_items:
            item_id = item["id"]
            opts_cls = self.options_model(item_id)
            order_cls = self.order_model(item_id)
            base = self.base_prices[item_id]
            size_mods = self.item_size_modifiers.get(item_id, {})
            parts: list[str] = []

            for field_name, field_info in opts_cls.model_fields.items():
                choices = self._choices_from_annotation(field_info.annotation)
                if not choices:
                    continue

                default_val = (
                    None
                    if field_info.is_required()
                    else self._field_default_str(field_info.default)
                )
                if field_name == "size":
                    size_parts = []
                    for choice in choices:
                        price = base + size_mods.get(choice, 0.0)
                        marker = "*" if choice == default_val else ""
                        size_parts.append(f"{marker}{choice}({self._fmt_price(price)})")
                    parts.append(f"size: {' / '.join(size_parts)}")
                    continue

                if field_info.is_required():
                    parts.append(f"[REQUIRED] {field_name}: {'/'.join(choices)}")
                else:
                    labeled = [
                        f"*{choice}" if choice == default_val else choice
                        for choice in choices
                    ]
                    parts.append(f"{field_name}: {'/'.join(labeled)}")

            extras = self._extras_for_order(order_cls)
            if extras:
                formatted = [
                    f"{extra}(+{self._fmt_price(self.extra_prices.get(extra, 0.0))})"
                    for extra in extras
                ]
                parts.append(f"extras: {', '.join(formatted)}")

            lines.append(f"item_id: {item_id:<{pad}}— {' | '.join(parts)}")

        return "\n".join(lines)

    @staticmethod
    def _fmt_price(price: float) -> str:
        return f"${int(price)}" if price == int(price) else f"${price:.2f}"

    @staticmethod
    def _field_default_str(default: Any) -> str:
        if isinstance(default, StrEnum):
            return default.value
        return str(default)

    @staticmethod
    def _pascal_case(value: str) -> str:
        return "".join(part.capitalize() for part in value.split("_"))

    @staticmethod
    def _literal_type(*values: str) -> Any:
        return Literal.__getitem__(tuple(values))

    @classmethod
    def _option_annotation(cls, field_name: str, choices: list[str]) -> Any:
        sml = [size.value for size in SmallMediumLargeSize]
        rl = [size.value for size in RegularLargeSize]
        if field_name == "size" and choices == sml:
            return SmallMediumLargeSize
        if field_name == "size" and choices == rl:
            return RegularLargeSize
        return cls._literal_type(*choices)

    def _build_options_model(self, item: dict[str, Any]) -> type[BaseModel]:
        item_id = item["id"]
        option_fields: dict[str, tuple[Any, Any]] = {}

        for field_name, option_cfg in item.get("options", {}).items():
            choices = list(option_cfg["choices"])
            annotation = self._option_annotation(field_name, choices)
            default = option_cfg.get("default")

            if default is not None and default not in choices:
                raise ValueError(
                    f"Default '{default}' is not valid for {item_id}.{field_name}"
                )

            if field_name == "size":
                self.item_size_modifiers[item_id] = {
                    choice: float(option_cfg.get("price_modifier", {}).get(choice, 0.0))
                    for choice in choices
                }

            if default is None and option_cfg.get("required", False):
                option_fields[field_name] = (annotation, ...)
                continue

            if isinstance(annotation, type) and issubclass(annotation, StrEnum):
                coerced_default = annotation(default)
            else:
                coerced_default = default
            option_fields[field_name] = (annotation, coerced_default)

        model_name = f"{self._pascal_case(item_id)}Options"
        return create_model(
            model_name, __base__=BaseModel, __module__=__name__, **option_fields
        )

    def _extras_field(self, item: dict[str, Any]) -> tuple[Any, Any]:
        extras_cfg = item.get("extras") or {}
        extra_ids: list[str] = []
        for extra in extras_cfg.get("choices", []):
            extra_id = extra["id"]
            extra_price = float(extra["price"])
            existing_price = self.extra_prices.get(extra_id)
            if existing_price is not None and existing_price != extra_price:
                raise ValueError(f"Extra '{extra_id}' has conflicting prices")
            self.extra_prices[extra_id] = extra_price
            extra_ids.append(extra_id)

        if not extra_ids:
            return list[str], Field(default_factory=list, max_length=0)
        return list[self._literal_type(*extra_ids)], Field(default_factory=list)

    def _build_order_model(
        self,
        item: dict[str, Any],
        options_model: type[BaseModel],
    ) -> type[MenuItemBase]:
        item_id = item["id"]
        name = item["name"]
        options_required = any(
            field_info.is_required()
            for field_info in options_model.model_fields.values()
        )
        options_field = (
            ... if options_required else Field(default_factory=options_model)
        )

        model_name = f"{self._pascal_case(item_id)}Order"
        return create_model(
            model_name,
            __base__=MenuItemBase,
            __module__=__name__,
            item_id=(self._literal_type(item_id), item_id),
            name=(str, name),
            options=(options_model, options_field),
            extras=self._extras_field(item),
        )

    def _build_order_type(self) -> type[OrderBase]:
        order_type = create_model(
            "Order",
            __base__=OrderBase,
            __module__=__name__,
            items=(Annotated[list[self._order_item_type], Field(min_length=1)], ...),
        )
        order_type._menu = self
        return order_type

    @staticmethod
    def _build_order_item_type(order_models: tuple[type[MenuItemBase], ...]) -> Any:
        if not order_models:
            raise ValueError("menu.yaml must define at least one order model")

        union_type: Any = order_models[0]
        for model in order_models[1:]:
            union_type = union_type | model
        return Annotated[union_type, Field(discriminator="item_id")]

    @staticmethod
    def _choices_from_annotation(annotation: Any) -> list[str]:
        origin = get_origin(annotation)
        if origin is Literal:
            return [str(arg) for arg in get_args(annotation)]
        if isinstance(annotation, type) and issubclass(annotation, StrEnum):
            return [member.value for member in annotation]
        return []

    @classmethod
    def _extras_for_order(cls, order_cls: type[BaseModel]) -> list[str]:
        field = order_cls.model_fields.get("extras")
        if field is None:
            return []
        args = get_args(field.annotation)
        if not args:
            return []
        return cls._choices_from_annotation(args[0])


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


class PlainToolResult(BaseModel):
    """Unstructured textual result for tools without a dedicated schema."""

    content: str = Field(description="Tool return text")


SubmitOrderResult = Annotated[
    Union[SubmitOrderSuccess, SubmitOrderFailure],
    Field(discriminator="success"),
]


class ToolCallInfo(BaseModel):
    """Structured record of a single tool invocation during an agent turn."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: SubmitOrderSuccess | SubmitOrderFailure | PlainToolResult


class PartialAgentResponse(BaseModel):
    """A partial text chunk emitted while the agent response is still streaming.

    Unlike ``AgentResponse``, this carries only the incremental text delta —
    tool call information is not yet available mid-stream.
    """

    message: str


class AgentResponse(PartialAgentResponse):
    """Structured return type for ``FoodOrderAgent.send()``."""

    tool_calls: list[ToolCallInfo] = Field(default_factory=list)

    @model_serializer(mode="wrap")
    def _serialize(self, handler: Any) -> dict[str, Any]:
        data = handler(self)
        if not self.tool_calls:
            data.pop("tool_calls", None)
        return data
