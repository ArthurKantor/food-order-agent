"""Tests for food_order schemas."""

import pytest
from pydantic import TypeAdapter, ValidationError

from food_order.schemas import (
    ClassicBurgerOptions,
    ClassicBurgerOrder,
    FriesOptions,
    FriesOrder,
    MilkshakeOptions,
    MilkshakeOrder,
    Order,
    SodaOrder,
    SpicyBurgerOptions,
    SpicyBurgerOrder,
    SubmitOrderFailure,
    SubmitOrderResult,
    SubmitOrderSuccess,
    compute_item_price,
)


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
        assert compute_item_price(item) == pytest.approx(3.50)

    def test_size_modifier(self):
        item = FriesOrder(options=FriesOptions(size="large"))
        assert compute_item_price(item) == pytest.approx(5.00)

    def test_extras_price(self):
        item = ClassicBurgerOrder(extras=["cheese", "bacon"])
        assert compute_item_price(item) == pytest.approx(11.00)

    def test_quantity_multiplied(self):
        item = SodaOrder(quantity=3)
        assert compute_item_price(item) == pytest.approx(6.00)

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
