"""Tests for food_order schemas."""

import pytest
from pydantic import TypeAdapter, ValidationError

from food_order.schemas import (
    AgentResponse,
    Menu,
    PlainToolResult,
    SubmitOrderFailure,
    SubmitOrderResult,
    SubmitOrderSuccess,
    ToolCallInfo,
)

MENU = Menu()
Order = MENU.order_type()

ClassicBurgerOptions = MENU.options_model("classic_burger")
ClassicBurgerOrder = MENU.order_model("classic_burger")
FriesOptions = MENU.options_model("fries")
FriesOrder = MENU.order_model("fries")
MilkshakeOptions = MENU.options_model("milkshake")
MilkshakeOrder = MENU.order_model("milkshake")
SodaOrder = MENU.order_model("soda")
SpicyBurgerOptions = MENU.options_model("spicy_burger")
SpicyBurgerOrder = MENU.order_model("spicy_burger")


class TestItemValidation:
    def test_valid_classic_burger(self):
        item = ClassicBurgerOrder(
            options=ClassicBurgerOptions(size="large", patty="chicken"),
            extras=["cheese", "bacon"],
        )
        assert item.item_id == "classic_burger"
        assert item.options.size == "large"

    def test_invalid_size_rejected(self):
        with pytest.raises(ValidationError):
            ClassicBurgerOrder(options=ClassicBurgerOptions(size="mega"))

    def test_invalid_extra_rejected(self):
        with pytest.raises(ValidationError):
            ClassicBurgerOrder(extras=["pineapple"])

    def test_quantity_must_be_positive(self):
        with pytest.raises(ValidationError):
            FriesOrder(quantity=0)

    def test_milkshake_requires_flavor(self):
        with pytest.raises(ValidationError):
            MilkshakeOrder(options=MilkshakeOptions(size="regular"))


class TestOrder:
    def test_valid_order(self):
        order = Order(
            items=[
                SpicyBurgerOrder(
                    options=SpicyBurgerOptions(size="large"),
                    extras=["cheese"],
                ),
                FriesOrder(options=FriesOptions(size="small")),
            ],
        )
        assert len(order.items) == 2

    def test_empty_items_rejected(self):
        with pytest.raises(ValidationError):
            Order(items=[])

    def test_duplicate_extras_rejected(self):
        with pytest.raises(ValidationError):
            Order(
                items=[ClassicBurgerOrder(extras=["cheese", "cheese"])],
            )


class TestPricing:
    def test_base_price(self):
        item = FriesOrder()
        assert MENU.compute_item_price(item) == pytest.approx(3.50)

    def test_size_modifier(self):
        item = FriesOrder(options=FriesOptions(size="large"))
        assert MENU.compute_item_price(item) == pytest.approx(5.00)

    def test_extras_price(self):
        item = ClassicBurgerOrder(extras=["cheese", "bacon"])
        assert MENU.compute_item_price(item) == pytest.approx(11.00)

    def test_quantity_multiplied(self):
        item = SodaOrder(quantity=3)
        assert MENU.compute_item_price(item) == pytest.approx(6.00)

    def test_order_total(self):
        order = Order(
            items=[
                SpicyBurgerOrder(
                    options=SpicyBurgerOptions(size="large"),
                    extras=["cheese"],
                ),
                FriesOrder(options=FriesOptions(size="large")),
            ],
        )
        assert order.total_price == pytest.approx(17.50)


class TestMenuGeneration:
    def test_menu_board_generated_from_yaml(self):
        menu_board = MENU.menu_board()
        assert "item_id: classic_burger" in menu_board
        assert "[REQUIRED] flavor: vanilla/chocolate/strawberry/oreo" in menu_board

    def test_menu_instances_generate_distinct_model_classes(self):
        other_menu = Menu()
        assert other_menu.order_model("fries") is not FriesOrder
        other_order = other_menu.order_type()(
            items=[
                other_menu.order_model("fries")(
                    options=other_menu.options_model("fries")(size="large")
                )
            ]
        )
        assert other_order.total_price == pytest.approx(5.00)


_result_adapter: TypeAdapter[SubmitOrderResult] = TypeAdapter(SubmitOrderResult)


class TestSubmitOrderResult:
    def test_success_response_parsed(self):
        payload = {
            "success": True,
            "order_id": "ORD-12345",
            "total": 13.00,
            "estimated_time": "15-20 minutes",
        }
        result = _result_adapter.validate_python(payload)
        assert isinstance(result, SubmitOrderSuccess)
        assert result.order_id == "ORD-12345"
        assert result.total == pytest.approx(13.00)
        assert result.estimated_time == "15-20 minutes"

    def test_failure_response_parsed(self):
        payload = {
            "success": False,
            "error": "Order total ($52.00) exceeds $50 limit.",
        }
        result = _result_adapter.validate_python(payload)
        assert isinstance(result, SubmitOrderFailure)
        assert "exceeds" in result.error

    def test_success_requires_order_id(self):
        with pytest.raises(ValidationError):
            _result_adapter.validate_python(
                {"success": True, "total": 10.00, "estimated_time": "10 min"}
            )

    def test_failure_requires_error_message(self):
        with pytest.raises(ValidationError):
            _result_adapter.validate_python({"success": False})


class TestAgentResponseSchema:
    @pytest.mark.parametrize(
        ("message", "expected_dump"),
        [
            (
                "Large Classic Burger with cheese. Anything else?",
                {"message": "Large Classic Burger with cheese. Anything else?"},
            ),
            (
                "Updated: Regular Classic Burger with cheese. Anything else?",
                {
                    "message": "Updated: Regular Classic Burger with cheese. Anything else?"
                },
            ),
        ],
    )
    def test_message_only_response_omits_empty_tool_calls_on_dump(
        self, message, expected_dump
    ):
        response = AgentResponse.model_validate({"message": message})
        assert response.tool_calls == []
        assert response.model_dump(mode="json") == expected_dump

    def test_submit_order_tool_call_uses_structured_result(self):
        response = AgentResponse.model_validate(
            {
                "message": "Order submitted! Order #ORD-12345. Estimated time: 15-20 minutes.",
                "tool_calls": [
                    {
                        "name": "submit_order",
                        "arguments": {
                            "items": [
                                {
                                    "item_id": "classic_burger",
                                    "name": "Classic Burger",
                                    "quantity": 1,
                                    "options": {"size": "regular", "patty": "beef"},
                                    "extras": ["cheese"],
                                }
                            ],
                            "special_instructions": None,
                        },
                        "result": {
                            "success": True,
                            "order_id": "ORD-12345",
                            "total": 9.50,
                            "estimated_time": "15-20 minutes",
                        },
                    }
                ],
            }
        )
        assert isinstance(response.tool_calls[0].result, SubmitOrderSuccess)
        assert response.tool_calls[0].result.order_id == "ORD-12345"

    def test_non_submit_tool_call_can_use_plain_text_result(self):
        response = AgentResponse(
            message="Would you like to place this order?",
            tool_calls=[
                ToolCallInfo(
                    name="stage_order",
                    arguments={"items": [], "special_instructions": None},
                    result=PlainToolResult(content="---CONFIRM ORDER---"),
                )
            ],
        )
        assert isinstance(response.tool_calls[0].result, PlainToolResult)
        assert response.tool_calls[0].result.content == "---CONFIRM ORDER---"

    def test_submit_order_failure_is_parsed_into_failure_model(self):
        tool_call = ToolCallInfo.model_validate(
            {
                "name": "submit_order",
                "arguments": {"items": [], "special_instructions": None},
                "result": {
                    "success": False,
                    "error": "Kitchen is currently busy. Please try again.",
                },
            }
        )
        assert isinstance(tool_call.result, SubmitOrderFailure)
        assert "busy" in tool_call.result.error
