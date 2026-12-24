from __future__ import annotations as _annotations

import json
import random

from agents import FunctionTool, RunContextWrapper, function_tool
from agents.tool_context import ToolContext
from chatkit.types import ClientEffectEvent, ProgressUpdateEvent

from .context import AirlineAgentChatContext
from .demo_data import MOCK_ITINERARIES, get_itinerary_for_flight, select_booking
from .seats import CABINS, EXIT_ROWS, OCCUPIED, SEATS, describe_seat, seat_code, seating_faq


@function_tool(
    name_override="faq_lookup_tool", description_override="Lookup frequently asked questions."
)
async def faq_lookup_tool(question: str) -> str:
    """Lookup answers to frequently asked questions."""
    q = question.lower()
    if "bag" in q or "luggage" in q:
        return _baggage_answer(q)
    if "compensation" in q or "delay" in q or "voucher" in q:
        return (
            "For lengthy delays we provide duty-of-care: hotel and meal vouchers plus ground transport where needed. "
            "If the delay is over 3 hours or causes a missed connection, we also open a compensation case and can offer miles or travel credit. "
            "A Refunds & Compensation agent can submit the case and share the voucher details with you."
        )
    if "wifi" in q.replace("-", "").replace("‑", "").replace(" ", ""):
        return "We have free wifi on the plane, join Airline-Wifi"
    if any(
        term in q for term in ("seat", "exit row", "economy plus", "business class", "capacity")
    ):
        return seating_faq()
    return "I'm sorry, I don't know the answer to that question."


def _select_tool_booking(
    context: ToolContext[AirlineAgentChatContext],
    tool: FunctionTool,
    confirmation_number: str,
    flight_number: str | None,
) -> str | None:
    # Non-strict callers can send conflicting identifiers that the SDK silently drops.
    pairs = json.loads(context.tool_arguments, object_pairs_hook=list)
    keys = {key for key, _ in pairs}
    if len(keys) != len(pairs) or keys.difference(tool.params_json_schema["properties"]):
        return "Unexpected or duplicate booking details. No change was made."
    return select_booking(context.context.state, confirmation_number, flight_number)


@function_tool
async def get_trip_details(
    context: ToolContext[AirlineAgentChatContext], confirmation_number: str
) -> str:
    """Look up the flights, status and seat on the booking the customer named. Changes nothing."""
    error = _select_tool_booking(context, get_trip_details, confirmation_number, None)
    if error:
        return error
    state = context.context.state
    legs = [
        f"{leg['flight_number']} {leg['origin']} -> {leg['destination']}, "
        f"departs {leg['departure']}, status: {leg['status']}"
        for leg in state.itinerary or []
    ]
    return (
        f"Booking {state.confirmation_number}: {'; '.join(legs)}. "
        f"Seat {state.seat_number or 'unassigned'} on {state.flight_number}."
    )


@function_tool
async def check_seat(seat: str) -> str:
    """Check whether a seat is open and whether it is a window, middle or aisle seat. Changes nothing."""
    code = seat.strip().upper()
    if code not in SEATS:
        return f"Seat {code} is not on this plane."
    return f"Seat {code} is {'taken' if code in OCCUPIED else 'open'}: {describe_seat(code)}."


@function_tool
async def update_seat(
    context: ToolContext[AirlineAgentChatContext],
    confirmation_number: str,
    new_seat: str,
    flight_number: str | None = None,
) -> str:
    """Change a seat, after the customer said yes to this exact change. Pass their flight if specified."""
    state = context.context.state
    seat = new_seat.strip().upper()
    if not confirmation_number.strip() or not seat:
        return "A confirmation number and seat are required. No change was made."
    if seat not in SEATS:
        return (
            "That seat is not on this plane. No change was made. Please choose a seat on the map."
        )
    if seat in OCCUPIED:
        return f"Seat {seat} is occupied. No change was made. Please choose an available seat."
    error = _select_tool_booking(context, update_seat, confirmation_number, flight_number)
    if error:
        return error
    previous = state.seat_number
    trip = f"on flight {state.flight_number} for confirmation {state.confirmation_number}"
    if previous and seat_code(previous) == seat:
        return f"Seat {seat} was already assigned {trip}. No change was made."

    state.seat_number = seat
    if previous:
        return f"Changed seat from {previous} to {seat} {trip}."
    return f"Assigned seat {seat} {trip}."


@function_tool(
    name_override="flight_status_tool", description_override="Lookup status for a flight."
)
async def flight_status_tool(
    context: RunContextWrapper[AirlineAgentChatContext], flight_number: str
) -> str:
    """Lookup the status for a flight using mock itineraries."""
    flight_number = flight_number.strip().upper()
    await context.context.stream(
        ProgressUpdateEvent(text=f"Checking status for {flight_number}...")
    )
    match = get_itinerary_for_flight(flight_number)
    if match:
        scenario_key, itinerary = match
        segments = itinerary.get("segments", [])
        rebook_options = itinerary.get("rebook_options", [])
        segment = next(
            (
                seg
                for seg in segments
                if seg.get("flight_number", "").lower() == flight_number.lower()
            ),
            None,
        )
        if segment:
            # A flight number does not say whose booking it is. Never load one from a status inquiry.
            route = f"{segment.get('origin', 'Unknown')} to {segment.get('destination', 'Unknown')}"
            details = [
                f"Flight {flight_number} ({route})",
                f"Status: {segment.get('status', 'On time')}",
            ]
            if segment.get("gate"):
                details.append(f"Gate: {segment['gate']}")
            if segment.get("departure") and segment.get("arrival"):
                details.append(f"Scheduled {segment['departure']} -> {segment['arrival']}")
            if scenario_key == "disrupted" and segment.get("flight_number") == "PA441":
                details.append(
                    "This delay will cause a missed connection to NY802. Reaccommodation is recommended."
                )
            await context.context.stream(
                ProgressUpdateEvent(text=f"Found status for flight {flight_number}")
            )
            return " | ".join(details)
        replacement = next(
            (
                seg
                for seg in rebook_options
                if seg.get("flight_number", "").lower() == flight_number.lower()
            ),
            None,
        )
        if replacement:
            route = f"{replacement.get('origin', 'Unknown')} to {replacement.get('destination', 'Unknown')}"
            seat = replacement.get("seat", "auto-assign")
            await context.context.stream(
                ProgressUpdateEvent(text=f"Found alternate flight {flight_number}")
            )
            return (
                f"Replacement flight {flight_number} ({route}) is available. "
                f"Departure {replacement.get('departure')} arriving {replacement.get('arrival')}. Available seat {seat}."
            )
    await context.context.stream(ProgressUpdateEvent(text=f"Could not find flight {flight_number}"))
    return f"No status found for flight {flight_number}. Please check the flight number."


def _baggage_answer(q: str) -> str:
    if any(word in q for word in ("missing", "lost", "delayed", "didn't arrive")):
        return (
            "File a claim at the airport baggage desk and keep the reference number for tracking."
        )
    if any(word in q for word in ("fee", "overweight", "cost")):
        return "Overweight bag fee is $75."
    return (
        "One carry-on (under 50 pounds, 22 x 14 x 9 inches) and one checked bag "
        "(up to 50 lbs) are included. If a bag is delayed or missing, file a baggage "
        "claim at the airport baggage desk and keep the reference number for tracking."
    )


@function_tool
async def baggage_tool(query: str) -> str:
    """Look up baggage allowances, fees and instructions for missing or delayed bags."""
    return _baggage_answer(query.lower())


def _replacement_options(context: AirlineAgentChatContext) -> list[dict[str, str]]:
    scenario = context.state.scenario
    return MOCK_ITINERARIES[scenario]["rebook_options"] if scenario else []


@function_tool
async def get_matching_flights(
    context: ToolContext[AirlineAgentChatContext], confirmation_number: str
) -> str:
    """List the only flights that can replace a disrupted one on the customer's booking. Books nothing."""
    chat = context.context
    await chat.stream(ProgressUpdateEvent(text="Scanning for matching flights..."))
    error = _select_tool_booking(context, get_matching_flights, confirmation_number, None)
    if error:
        return error
    state = chat.state
    options = _replacement_options(chat)
    await chat.stream(ProgressUpdateEvent(text=f"Found {len(options)} matching flight option(s)"))
    if not options:
        return (
            f"No other flights are available for confirmation {state.confirmation_number}. "
            f"The customer is still on {state.flight_number}. Nothing was booked."
        )
    lines = [
        f"{opt['flight_number']} {opt['origin']} -> {opt['destination']} "
        f"dep {opt['departure']} arr {opt['arrival']} | seat {opt['seat']} | {opt['note']}"
        for opt in options
    ]
    lines.append("Nothing is booked yet. Ask the customer which flight they want.")
    if state.scenario == "disrupted":
        lines.append(
            "These options arrive in Austin the next day. Overnight hotel and meals are covered."
        )
    return "Matching flights:\n" + "\n".join(lines)


@function_tool
async def book_new_flight(
    context: ToolContext[AirlineAgentChatContext], confirmation_number: str, flight_number: str
) -> str:
    """Rebook onto a flight from get_matching_flights, after the customer picked it by number and said yes."""
    chat = context.context
    error = _select_tool_booking(context, book_new_flight, confirmation_number, None)
    if error:
        return error
    state = chat.state
    options = {opt["flight_number"]: opt for opt in _replacement_options(chat)}
    selection = options.get(flight_number.strip().upper())
    if selection is None:
        available = ", ".join(options) or "none"
        return (
            f"{flight_number} is not an available flight for confirmation "
            f"{state.confirmation_number}. Nothing was booked. Available flights: {available}."
        )
    if any(leg["flight_number"] == selection["flight_number"] for leg in state.itinerary or []):
        return (
            f"Confirmation {state.confirmation_number} is already booked on {selection['flight_number']}. "
            "No change was made."
        )
    await chat.stream(ProgressUpdateEvent(text="Booking replacement flight..."))
    # A replacement takes the place of any flight already booked on the same route.
    itinerary = [
        leg
        for leg in state.itinerary or []
        if (leg["origin"], leg["destination"]) != (selection["origin"], selection["destination"])
    ]
    itinerary.append(
        {
            "flight_number": selection["flight_number"],
            "origin": selection["origin"],
            "destination": selection["destination"],
            "departure": selection["departure"],
            "arrival": selection["arrival"],
            "status": "Confirmed replacement flight",
            "gate": "TBD",
            "seat": selection["seat"],
        }
    )
    state.itinerary = itinerary
    state.select_flight(selection["flight_number"])
    await chat.stream(
        ProgressUpdateEvent(
            text=f"Rebooked to {selection['flight_number']} with seat {state.seat_number}",
        )
    )
    return (
        f"Rebooked to {selection['flight_number']} from {selection['origin']} to {selection['destination']}. "
        f"Departure {selection['departure']}, arrival {selection['arrival']} (next day arrival in Austin). "
        f"Seat assigned: {state.seat_number}. Confirmation {state.confirmation_number}."
    )


@function_tool(
    name_override="assign_special_service_seat",
    description_override=(
        "Assign a medical seat, after the customer said yes to this exact change. "
        "Front row requests get seat 1A, others 2A."
    ),
)
async def assign_special_service_seat(
    context: ToolContext[AirlineAgentChatContext],
    confirmation_number: str,
    seat_request: str = "front row for medical needs",
    flight_number: str | None = None,
) -> str:
    """Assign a special service seat and record the request."""
    ctx_state = context.context.state
    error = _select_tool_booking(
        context, assign_special_service_seat, confirmation_number, flight_number
    )
    if error:
        return error
    preferred_seat = "1A" if "front" in seat_request.lower() else "2A"
    ctx_state.seat_number = preferred_seat
    ctx_state.special_service_note = seat_request
    return (
        f"Secured {seat_request} seat {preferred_seat} on flight {ctx_state.flight_number}. "
        f"Confirmation {ctx_state.confirmation_number} noted with special service flag."
    )


@function_tool
async def issue_compensation(
    context: ToolContext[AirlineAgentChatContext],
    confirmation_number: str,
    reason: str = "Delay causing missed connection",
) -> str:
    """Open a compensation case and issue hotel/meal vouchers, after the customer said yes to it."""
    error = _select_tool_booking(context, issue_compensation, confirmation_number, None)
    if error:
        return error
    await context.context.stream(ProgressUpdateEvent(text="Opening compensation case..."))
    ctx_state = context.context.state
    itinerary = MOCK_ITINERARIES[ctx_state.scenario or ""]
    case_id = ctx_state.compensation_case_id or f"CMP-{random.randint(1000, 9999)}"
    ctx_state.compensation_case_id = case_id
    voucher_values = list(itinerary["vouchers"].values())
    if voucher_values:
        ctx_state.vouchers = voucher_values
    else:
        ctx_state.vouchers = ctx_state.vouchers or []
    vouchers_text = (
        "; ".join(ctx_state.vouchers)
        if ctx_state.vouchers
        else "Documented compensation with no vouchers required."
    )
    await context.context.stream(ProgressUpdateEvent(text=f"Issued vouchers for case {case_id}"))
    return (
        f"Opened compensation case {case_id} for: {reason}. "
        f"Issued: {vouchers_text}. Keep receipts for any hotel or meal costs and attach them to this case."
    )


@function_tool(
    name_override="display_seat_map",
    description_override="Display an interactive seat map to the customer so they can choose a new seat.",
)
async def display_seat_map(
    context: ToolContext[AirlineAgentChatContext],
    confirmation_number: str,
    flight_number: str | None = None,
) -> str:
    """Open the map for a validated booking. A selection is a separate user request."""
    chat = context.context
    chat.seat_map = None
    error = _select_tool_booking(context, display_seat_map, confirmation_number, flight_number)
    if error:
        return error
    state = chat.state
    chat.seat_map = ClientEffectEvent(
        name="display_seat_map",
        data={
            "thread_id": chat.thread.id,
            "confirmation_number": state.confirmation_number,
            "flight_number": state.flight_number,
            "selected": seat_code(state.seat_number) if state.seat_number else None,
            "cabins": CABINS,
            "occupied": sorted(OCCUPIED),
            "exit_rows": EXIT_ROWS,
        },
    )
    return f"Seat map ready for {state.flight_number}. Ask the customer to select a seat. No change was made."


@function_tool
async def cancel_flight(
    context: ToolContext[AirlineAgentChatContext],
    confirmation_number: str,
    flight_number: str,
) -> str:
    """Simulate cancelling the flight and confirmation the customer explicitly asked to cancel."""
    state = context.context.state
    error = _select_tool_booking(context, cancel_flight, confirmation_number, flight_number)
    if error:
        return error
    return (
        f"Simulated cancellation of flight {state.flight_number} for confirmation "
        f"{state.confirmation_number}. This is a demo: nothing was really cancelled, "
        "and the booking and seat are unchanged. Tell the customer this."
    )
