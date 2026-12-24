import json
from datetime import datetime
from unittest import IsolatedAsyncioTestCase

from agents import Handoff, RunContextWrapper, handoff
from agents.tool_context import ToolContext
from chatkit.types import ThreadMetadata

from airline.agents import booking_cancellation_agent, seat_special_services_agent, triage_agent
from airline.context import AirlineAgentChatContext, create_initial_context
from airline.demo_data import apply_itinerary_defaults
from airline.tools import (
    assign_special_service_seat,
    book_new_flight,
    cancel_flight,
    flight_status_tool,
    get_matching_flights,
    get_trip_details,
    issue_compensation,
    update_seat,
)
from memory_store import MemoryStore


class BookingTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.chat = AirlineAgentChatContext(
            thread=ThreadMetadata(id="test", created_at=datetime.now()),
            store=MemoryStore(),
            request_context={},
            state=create_initial_context(),
        )

    async def invoke(self, tool, **kwargs):
        return await self.invoke_raw(tool, json.dumps(kwargs))

    async def invoke_raw(self, tool, args):
        context = ToolContext(
            context=self.chat,
            tool_name=tool.name,
            tool_call_id="test",
            tool_arguments=args,
        )
        return await tool.on_invoke_tool(context, args)

    async def test_fresh_handoffs_do_not_choose_a_passenger(self):
        for target in (booking_cancellation_agent, seat_special_services_agent):
            for route in triage_agent.handoffs:
                transfer = route if isinstance(route, Handoff) else handoff(route)
                if transfer.agent_name == target.name:
                    await transfer.on_invoke_handoff(RunContextWrapper(context=self.chat), "{}")
                    self.assertEqual(self.chat.state, create_initial_context())
                    break
            else:
                self.fail(f"Missing handoff to {target.name}")

    async def test_move_and_repeat_on_known_booking(self):
        apply_itinerary_defaults(self.chat.state, "disrupted")
        moved = await self.invoke(update_seat, confirmation_number="IR-D204", new_seat="12C")
        self.assertIn("from 14C to 12C", moved)
        self.assertEqual(self.chat.state.seat_number, "12C")

        repeated = await self.invoke(update_seat, confirmation_number="IR-D204", new_seat="12C")
        self.assertIn("already assigned", repeated)
        self.assertIn("12C", repeated)

    async def test_rebooked_seat_label_is_not_part_of_the_seat_code(self):
        await self.invoke(book_new_flight, confirmation_number="IR-D204", flight_number="NY950")
        self.assertEqual(self.chat.state.seat_number, "2A (front row)")
        result = await self.invoke(update_seat, confirmation_number="IR-D204", new_seat="2A")
        self.assertIn("already assigned", result)
        self.assertEqual(self.chat.state.seat_number, "2A (front row)")

    async def test_applying_defaults_does_not_invent_a_previous_seat(self):
        self.chat.state.confirmation_number = "IR-D204"
        result = await self.invoke(update_seat, confirmation_number="IR-D204", new_seat="14C")
        self.assertIn("Assigned seat 14C", result)
        self.assertEqual(self.chat.state.seat_number, "14C")

    async def test_different_confirmation_does_not_inherit_the_previous_seat(self):
        state = self.chat.state
        apply_itinerary_defaults(state, "disrupted")
        state.vouchers = ["hotel"]
        state.special_service_note = "front row"
        result = await self.invoke(update_seat, confirmation_number=" ll0ez6 ", new_seat="15A")
        self.assertNotIn("14C", result)
        self.assertIn("FLT-123", result)
        expected = create_initial_context()
        apply_itinerary_defaults(expected, "on_time")
        expected.seat_number = "15A"
        self.assertEqual(state.model_dump(), expected.model_dump())

    async def test_case_and_whitespace_do_not_turn_a_repeat_into_a_move(self):
        apply_itinerary_defaults(self.chat.state, "disrupted")
        result = await self.invoke(update_seat, confirmation_number=" ir-d204 ", new_seat=" 14c ")
        self.assertIn("already assigned", result)
        self.assertEqual(self.chat.state.seat_number, "14C")

    async def test_blank_input_leaves_booking_untouched(self):
        for confirmation, seat in [(" ", "12C"), ("IR-D204", " ")]:
            result = await self.invoke(update_seat, confirmation_number=confirmation, new_seat=seat)
            self.assertIn("required", result)
            self.assertEqual(self.chat.state, create_initial_context())

    async def test_cancel_uses_supplied_booking(self):
        apply_itinerary_defaults(self.chat.state, "disrupted")
        result = await self.invoke(
            cancel_flight, confirmation_number=" ll0ez6 ", flight_number=" flt-123 "
        )
        self.assertIn("Simulated cancellation of flight FLT-123 for confirmation LL0EZ6", result)
        self.assertIn("nothing was really cancelled", result)
        self.assertEqual(self.chat.state.passenger_name, "Taylor Lee")
        self.assertEqual(self.chat.state.seat_number, "23A")

    async def test_invalid_booking_never_changes_state(self):
        await self.invoke(book_new_flight, confirmation_number="IR-D204", flight_number="NY950")
        before = self.chat.state.model_copy(deep=True)
        for tool, extra in [
            (update_seat, {"new_seat": "15A"}),
            (assign_special_service_seat, {"seat_request": "front row"}),
            (cancel_flight, {}),
        ]:
            for confirmation, flight in [
                (" ", "PA441"),
                ("UNKNOWN", "FLT-123"),
                ("LL0EZ6", "PA441"),
                ("IR-D204", "NY802"),
                ("IR-D204", "NY982"),
                ("IR-D204", " "),
            ]:
                with self.subTest(tool=tool.name, confirmation=confirmation, flight=flight):
                    result = await self.invoke(
                        tool, confirmation_number=confirmation, flight_number=flight, **extra
                    )
                    self.assertIn("No change", result)
                    self.assertEqual(self.chat.state, before)

    def test_cancellation_requires_both_identifiers(self):
        schema = cancel_flight.params_json_schema
        self.assertEqual(set(schema["required"]), {"confirmation_number", "flight_number"})
        self.assertFalse(schema["additionalProperties"])

    async def test_extra_or_duplicate_identifiers_cannot_be_silently_ignored(self):
        for tool, args in [
            (update_seat, '{"confirmation_number":"LL0EZ6","new_seat":"15A","flight":"PA441"}'),
            (assign_special_service_seat, '{"confirmation_number":"LL0EZ6","flight":"PA441"}'),
            (
                cancel_flight,
                '{"confirmation_number":"IR-D204","confirmation":"LL0EZ6","flight_number":"PA441"}',
            ),
            (
                cancel_flight,
                '{"confirmation_number":"IR-D204","flight_number":"FLT-123","flight_number":"PA441"}',
            ),
        ]:
            with self.subTest(tool=tool.name, args=args):
                result = await self.invoke_raw(tool, args)
                self.assertIn("No change", result)
                self.assertEqual(self.chat.state, create_initial_context())

    async def test_rebooking_does_not_move_first_leg_seat_to_the_connection(self):
        await self.invoke(assign_special_service_seat, confirmation_number="IR-D204")
        await self.invoke(book_new_flight, confirmation_number="IR-D204", flight_number="NY950")
        self.assertIsNone(self.chat.state.special_service_note)
        result = await self.invoke(
            update_seat, confirmation_number="IR-D204", flight_number="PA441", new_seat="1A"
        )
        self.assertIn("already assigned", result)
        self.assertEqual(self.chat.state.special_service_note, "front row for medical needs")

    async def test_rebooked_leg_survives_lookups_and_booking_switches(self):
        await self.invoke(book_new_flight, confirmation_number="IR-D204", flight_number="NY950")
        await self.invoke(flight_status_tool, flight_number="NY982")
        await self.invoke(update_seat, confirmation_number="LL0EZ6", new_seat="15A")
        result = await self.invoke(update_seat, confirmation_number="IR-D204", new_seat="2A")
        self.assertIn("already assigned", result)
        self.assertEqual(self.chat.state.seat_number, "2A (front row)")
        result = await self.invoke(
            cancel_flight, confirmation_number="IR-D204", flight_number="NY950"
        )
        self.assertIn("Simulated cancellation of flight NY950 for confirmation IR-D204", result)
        self.assertEqual(
            [leg["flight_number"] for leg in self.chat.state.itinerary or []], ["PA441", "NY950"]
        )

    async def test_only_a_listed_flight_can_be_booked(self):
        for confirmation, flight in [
            ("IR-D204", "NY960"),
            ("IR-D204", ""),
            ("LL0EZ6", "FLT-101"),
            ("LL0EZ6", "NY950"),
        ]:
            with self.subTest(confirmation=confirmation, flight=flight):
                result = await self.invoke(
                    book_new_flight, confirmation_number=confirmation, flight_number=flight
                )
                self.assertIn("Nothing was booked", result)
                self.assertNotIn(self.chat.state.flight_number, ("NY950", "NY982"))
        schema = book_new_flight.params_json_schema
        self.assertEqual(set(schema["required"]), {"confirmation_number", "flight_number"})

    async def test_picking_another_replacement_takes_the_place_of_the_first(self):
        for flight in ("NY950", "NY982"):
            await self.invoke(book_new_flight, confirmation_number="IR-D204", flight_number=flight)
        self.assertEqual(
            [leg["flight_number"] for leg in self.chat.state.itinerary or []], ["PA441", "NY982"]
        )

    async def test_unknown_confirmation_never_loads_or_changes_a_booking(self):
        for tool, extra in [
            (get_trip_details, {}),
            (get_matching_flights, {}),
            (book_new_flight, {"flight_number": "NY950"}),
            (issue_compensation, {"reason": "Delay"}),
        ]:
            with self.subTest(tool=tool.name):
                result = await self.invoke(tool, confirmation_number="QX7P2M", **extra)
                self.assertIn("No booking found", result)
                self.assertEqual(self.chat.state, create_initial_context())

    async def test_flight_status_does_not_choose_a_booking(self):
        result = await self.invoke(flight_status_tool, flight_number="PA441")
        self.assertIn("Delayed 5 hours", result)
        self.assertEqual(self.chat.state, create_initial_context())

    async def test_trip_details_show_every_flight_on_the_booking(self):
        result = await self.invoke(get_trip_details, confirmation_number="ir-d204")
        for fact in ("PA441", "NY802", "Delayed 5 hours", "Seat 14C on PA441"):
            self.assertIn(fact, result)

    async def test_booking_the_same_flight_again_keeps_the_chosen_seat(self):
        booking = {"confirmation_number": "IR-D204", "flight_number": "NY982"}
        await self.invoke(book_new_flight, **booking)
        await self.invoke(update_seat, **booking, new_seat="10F")
        result = await self.invoke(book_new_flight, **booking)
        self.assertIn("already booked on NY982", result)
        self.assertEqual(self.chat.state.seat_number, "10F")
