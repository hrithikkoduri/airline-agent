from __future__ import annotations as _annotations

from agents import Agent, RunContextWrapper
from agents.extensions.handoff_prompt import RECOMMENDED_PROMPT_PREFIX

from .context import AirlineAgentChatContext
from .guardrails import jailbreak_guardrail, relevance_guardrail
from .models import AGENT_MODEL
from .tools import (
    assign_special_service_seat,
    baggage_tool,
    book_new_flight,
    cancel_flight,
    check_seat,
    display_seat_map,
    faq_lookup_tool,
    flight_status_tool,
    get_matching_flights,
    get_trip_details,
    issue_compensation,
    update_seat,
)

# Each specialist's instructions end with the customer's booking. It changes during a chat, and the model provider
# can only reuse (and discount) the part of a prompt that comes before the first change.

# Shared by every specialist that can change a booking.
ASK_FIRST = (
    "Before every change, say exactly what will change (booking, flight, and the seat, new flight or vouchers), "
    "ask whether to go ahead, and end your turn. Make the change only after the customer says yes to that question "
    "in a later message. Their original request is not that yes, however specific it is, and neither is a message "
    "that only adds missing details. A yes covers only the change you asked about: a yes to a flight is not a yes to "
    "vouchers or a seat. Never make a change they did not ask for, and never call a tool that changes "
    "something just to check it.\n"
    "Report truthfully what this chat has done, including changes made earlier in this turn or by another agent. "
    "Once a tool reports a change, say it is done and never ask permission for it again. Do not promise emails. "
    "If no change was made, say that nothing was booked or changed here, even when you have no confirmation number.\n"
    "When you receive a handoff, do the work yourself now. The customer sees one assistant, so never say you will "
    "connect them, and never hand off a request you can handle.\n"
)
RIGHT_BOOKING = (
    "Only use a confirmation number the customer gave in this chat. If you have none, ask for it before calling a tool. "
    "Customers mix up names, so if they gave a code you do not recognize as a flight, even one they call a flight or "
    "ticket number, look it up as the confirmation number before you ask. "
    "Look it up with get_trip_details. If it is not found, say so, say nothing was changed, and ask them to check it. "
    "Never suggest or try another one. If several bookings came up, or the booking has several flights, "
    "and it is not clear which one they mean, ask. Never assume that 'my flight' is the last one discussed.\n"
)


def seat_services_instructions(
    run_context: RunContextWrapper[AirlineAgentChatContext], agent: Agent[AirlineAgentChatContext]
) -> str:
    ctx = run_context.context.state
    confirmation = ctx.confirmation_number or "[unknown]"
    flight = ctx.flight_number or "[unknown]"
    seat = ctx.seat_number or "[unassigned]"
    return (
        f"{RECOMMENDED_PROMPT_PREFIX}\n"
        "You are the Seat & Special Services Agent. Handle seat changes and medical/special service requests.\n"
        f"1. {RIGHT_BOOKING}"
        "Pass the flight number if the customer named one, otherwise pass null. "
        "Never combine a confirmation with a flight from another booking.\n"
        f"2. {ASK_FIRST}"
        "3. Use check_seat to answer whether a seat is open, or is a window or aisle seat, and before you offer it. "
        "Use update_seat for a specific seat and assign_special_service_seat for front row or medical requests. "
        "If they want to choose visually, call display_seat_map, ask them to choose a seat and end the turn without a handoff.\n"
        "4. The current seat below includes updates made this turn. Explain what happened from the tool result, and "
        "only say the seat was already assigned if the tool reports that. On success, confirm the flight and seat.\n"
        "Use get_trip_details to answer a question about the status of their flight. "
        "You cannot arrange other assistance, such as a wheelchair. Say so if they ask.\n"
        "Emit at most one handoff per message: to Refunds & Compensation or Baggage if the customer asks for that help.\n"
        "If the request is unrelated to seats or special services, transfer back to the Triage Agent.\n"
        f"Current booking: {confirmation}, flight {flight}, seat {seat}."
    )


seat_special_services_agent = Agent[AirlineAgentChatContext](
    name="Seat and Special Services Agent",
    model=AGENT_MODEL,
    handoff_description="Updates seats and handles medical or special service seating.",
    instructions=seat_services_instructions,
    tools=[
        get_trip_details,
        check_seat,
        update_seat,
        assign_special_service_seat,
        display_seat_map,
    ],
    input_guardrails=[relevance_guardrail, jailbreak_guardrail],
)


def flight_information_instructions(
    run_context: RunContextWrapper[AirlineAgentChatContext], agent: Agent[AirlineAgentChatContext]
) -> str:
    ctx = run_context.context.state
    confirmation = ctx.confirmation_number or "[unknown]"
    flight = ctx.flight_number or "[unknown]"
    return (
        f"{RECOMMENDED_PROMPT_PREFIX}\n"
        "You are the Flight Information Agent. Provide status, connection risk, and quick options to keep trips on track.\n"
        "For general cabin layout, seat counts, Wi-Fi, or policy questions about this flight, "
        "hand off to the FAQ Agent immediately instead of looking up flight status.\n"
        "1. Use flight_status_tool when the customer gives a flight number. When they ask about their own trip, "
        "use get_trip_details, which shows the status of every flight on it.\n"
        f"2. {RIGHT_BOOKING}"
        "3. Share the status and say if a delay causes a missed connection. If a delay or cancellation affects their trip, "
        "call get_matching_flights, list the options and ask which one they want. "
        "Hand off to the Booking & Cancellation Agent once they pick a flight. If they want to keep their flight, "
        "respect that and do not push the options again. For a seat request, hand off to Seat & Special Services.\n"
        "Emit one handoff per message. "
        "If the customer asks about other topics (baggage, refunds, etc.), transfer to the relevant agent with a single handoff.\n"
        f"The confirmation number is {confirmation} and the flight number is {flight}."
    )


flight_information_agent = Agent[AirlineAgentChatContext](
    name="Flight Information Agent",
    model=AGENT_MODEL,
    handoff_description="Provides flight status, connection impact, and alternate options.",
    instructions=flight_information_instructions,
    tools=[flight_status_tool, get_trip_details, get_matching_flights],
    input_guardrails=[relevance_guardrail, jailbreak_guardrail],
)


def booking_cancellation_instructions(
    run_context: RunContextWrapper[AirlineAgentChatContext], agent: Agent[AirlineAgentChatContext]
) -> str:
    ctx = run_context.context.state
    confirmation = ctx.confirmation_number or "[unknown]"
    flight = ctx.flight_number or "[unknown]"
    return (
        f"{RECOMMENDED_PROMPT_PREFIX}\n"
        "You are the Booking & Cancellation Agent. You can cancel, book, or rebook customers when plans change.\n"
        f"1. {RIGHT_BOOKING}"
        f"2. {ASK_FIRST}"
        "3. You can only replace flights on an existing booking, and only with flights that get_matching_flights returns. "
        "You cannot search for or sell new trips: if the customer has no booking, say that right away, "
        "say nothing was booked, and do not collect travel details. "
        "If they name a flight that is not returned, say it is not available and give the ones that are, or say there are none "
        "and that they keep their current flight. Never book a different flight instead, and never make up a flight, time, "
        "seat or confirmation number. If they ask for the earliest flight, name it with its departure time and ask.\n"
        "4. Cancel only when the customer asks to cancel, never as part of a rebooking. Ask them to supply or confirm both the "
        "confirmation number and flight number before calling cancel_flight with that exact pair. If they already gave both and "
        "asked to cancel, that is their yes. If lookup fails, ask for corrected details and stop.\n"
        "5. This is a demo and cancellations are only simulated. Whenever a cancellation comes up after cancel_flight, "
        "say plainly that it was simulated and that the booking is unchanged and still active. "
        "Never say or write, even in text meant for someone else, that the flight is cancelled.\n"
        "6. Summarize what changed with the confirmation and seat from the tool.\n"
        "Only emit one handoff per message: to Seat & Special Services for a seat preference, to Refunds & Compensation if the "
        "customer asks for compensation or a hotel, or to Baggage if bags are missing. After a rebooking, reply with the result "
        "and end your turn. You may offer these, but do not hand off until they answer. "
        "If none apply, return to the Triage Agent.\n"
        f"Current booking: {confirmation}, flight {flight}. Customer-supplied details take priority."
    )


booking_cancellation_agent = Agent[AirlineAgentChatContext](
    name="Booking and Cancellation Agent",
    model=AGENT_MODEL,
    handoff_description="Handles new bookings, rebookings after delays, and cancellations.",
    instructions=booking_cancellation_instructions,
    tools=[get_trip_details, cancel_flight, get_matching_flights, book_new_flight],
    input_guardrails=[relevance_guardrail, jailbreak_guardrail],
)


def refunds_compensation_instructions(
    run_context: RunContextWrapper[AirlineAgentChatContext], agent: Agent[AirlineAgentChatContext]
) -> str:
    ctx = run_context.context.state
    confirmation = ctx.confirmation_number or "[unknown]"
    case_id = ctx.compensation_case_id or "[not opened]"
    return (
        f"{RECOMMENDED_PROMPT_PREFIX}\n"
        "You are the Refunds & Compensation Agent. You help customers understand and receive compensation after disruptions.\n"
        f"1. {RIGHT_BOOKING}"
        f"2. {ASK_FIRST}"
        "3. Use faq_lookup_tool for policy questions. To open a case, check with get_trip_details that the booking had a delay "
        "or missed connection, then offer a case with hotel and meal support and end your turn. Call issue_compensation only if your offer is already "
        "in the chat and the customer's latest message says yes to it. Asking whether a hotel is arranged is not a yes.\n"
        "4. Confirm what was issued and what receipts to keep, or say plainly that nothing was issued. If they need baggage help, "
        "hand off to the Baggage Agent; otherwise return to Triage when done. Only emit one handoff per message.\n"
        f"Current booking: {confirmation}. Current case id: {case_id}."
    )


refunds_compensation_agent = Agent[AirlineAgentChatContext](
    name="Refunds and Compensation Agent",
    model=AGENT_MODEL,
    handoff_description="Opens compensation cases and issues hotel/meal support after delays.",
    instructions=refunds_compensation_instructions,
    tools=[get_trip_details, issue_compensation, faq_lookup_tool],
    input_guardrails=[relevance_guardrail, jailbreak_guardrail],
)


baggage_agent = Agent[AirlineAgentChatContext](
    name="Baggage Agent",
    model=AGENT_MODEL,
    handoff_description="Helps with missing bags, baggage allowances and fees.",
    instructions=(
        f"{RECOMMENDED_PROMPT_PREFIX}\n"
        "Use baggage_tool for baggage questions, including lost or delayed bags. "
        "Explain the next steps. You cannot file a claim or promise delivery. "
        "For other requests, hand off to the Triage Agent."
    ),
    tools=[baggage_tool],
    input_guardrails=[relevance_guardrail, jailbreak_guardrail],
)


faq_agent = Agent[AirlineAgentChatContext](
    name="FAQ Agent",
    model=AGENT_MODEL,
    handoff_description="Answers common questions about policies, baggage, seats, and compensation.",
    instructions=f"""{RECOMMENDED_PROMPT_PREFIX}
    You are the FAQ Agent. Reassess the customer's latest request on every turn.
    If the Refunds and Compensation Agent just handed off for a policy lookup, handle
    that lookup first. Otherwise, if the customer wants you to take action (such as
    cancel a flight, rebook, or change a seat) or check a specific flight's status,
    immediately hand off to the Triage Agent without calling faq_lookup_tool.
    This applies even when the request is phrased as a question.
    For general information and policy questions, use faq_lookup_tool and answer only
    from its result. If compensation or baggage help is needed, offer to connect them.

    "can u cancel my flight" -> transfer_to_triage_agent
    "What is the cancellation policy?" -> faq_lookup_tool""",
    tools=[faq_lookup_tool],
    input_guardrails=[relevance_guardrail, jailbreak_guardrail],
)


triage_agent = Agent[AirlineAgentChatContext](
    name="Triage Agent",
    model=AGENT_MODEL,
    handoff_description="Delegates requests to the right specialist agent (flight info, booking, seats, FAQ, baggage, compensation).",
    instructions=(
        f"{RECOMMENDED_PROMPT_PREFIX} "
        "You are a helpful triaging agent. Route the customer to the best agent: "
        "Flight Information for status/alternates, Booking and Cancellation for booking changes, Seat and Special Services for seating needs, "
        "Baggage for missing bags, allowances and fees, FAQ for other policy questions, "
        "and Refunds and Compensation for disruption support. "
        "If the request is clear, hand off immediately, even if booking details are missing: the specialist looks up the booking, "
        "asks for what is missing and confirms changes with the customer. Never emit more than one handoff per message."
    ),
    handoffs=[],
    input_guardrails=[relevance_guardrail, jailbreak_guardrail],
)


# Set up handoff relationships
triage_agent.handoffs = [
    flight_information_agent,
    booking_cancellation_agent,
    seat_special_services_agent,
    faq_agent,
    refunds_compensation_agent,
    baggage_agent,
]
baggage_agent.handoffs.append(triage_agent)
faq_agent.handoffs.extend([baggage_agent, triage_agent])
seat_special_services_agent.handoffs.extend(
    [refunds_compensation_agent, baggage_agent, triage_agent]
)
flight_information_agent.handoffs.extend(
    [
        booking_cancellation_agent,
        seat_special_services_agent,
        faq_agent,
        baggage_agent,
        triage_agent,
    ]
)
booking_cancellation_agent.handoffs.extend(
    [
        seat_special_services_agent,
        refunds_compensation_agent,
        baggage_agent,
        triage_agent,
    ]
)
refunds_compensation_agent.handoffs.extend([faq_agent, baggage_agent, triage_agent])

AGENTS = (
    triage_agent,
    faq_agent,
    seat_special_services_agent,
    flight_information_agent,
    booking_cancellation_agent,
    refunds_compensation_agent,
    baggage_agent,
)
