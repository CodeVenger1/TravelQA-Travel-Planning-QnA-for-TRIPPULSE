import asyncio
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, ValidationError


try:
    from openai import AsyncOpenAI
except ImportError:
    AsyncOpenAI = None

try:
    from ollama import AsyncClient as OllamaAsyncClient
except ImportError:
    OllamaAsyncClient = None

from methods import QAGenerationResponse

# Logging configuration
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


# Prompt injection

PROMPT_TEMPLATE = """You are an expert benchmark architect and synthetic-dataset generator specializing in complex spatiotemporal reasoning and travel-plan evaluation.

Your task is to read one structured multi-day travel-plan JSON payload and create exactly seven rigorous natural-language QA pairs. The seven QA pairs must test different reasoning capabilities while remaining completely verifiable from the payload.

The output will be used as benchmark ground truth. Correctness, traceability, and category separation are more important than making the scenario sound realistic.

────────────────────────────────────────────────────────────────
0. CLOSED-WORLD EVIDENCE POLICY — NON-NEGOTIABLE
────────────────────────────────────────────────────────────────

Treat the supplied JSON payload as the complete source of truth.

You MAY:
- Quote values explicitly present in the JSON.
- Perform deterministic arithmetic on those values: addition, subtraction, comparison, unit conversion, percentage, time arithmetic, and duration arithmetic.
- Introduce a clearly marked hypothetical number only when the QUESTION explicitly states it as a what-if condition, such as “if the transit takes 15 minutes longer” or “if the entry fee rises from $30 to $50.” The answer may calculate only the consequences of that stated change.
- State that a conclusion is indeterminate when a required field is absent.

You MUST NOT:
- Use external knowledge, web knowledge, common sense, typical taxi speeds, typical opening hours, weather forecasts, maps, restaurant menus, exchange rates, accessibility features, booking policies, walking ability, or venue facts that are not explicitly in the JSON.
- Convert an environmental scenario in a question into a claim that the scenario will actually occur. For example, “If heavy rain begins at 13:10” is permitted; “It will rain at 13:10” is not.
- Infer that a venue satisfies a dietary, mobility, price, or booking requirement merely because its name sounds suitable.
- Invent a missing alternative route, taxi duration, venue cost, opening hour, reservation policy, or person capability.
- Claim that a traveler can maintain a calculated pace. You may state only the pace the plan requires and whether the JSON establishes that it is achievable.

Every factual clause in `reasoning_path` and `ground_truth_answer` must be either (a) quoted or derived from the input or (b) explicitly labeled as the hypothetical condition already stated in the question.

────────────────────────────────────────────────────────────────
1. REQUIRED OUTPUT CONTRACT
────────────────────────────────────────────────────────────────

Return ONLY one valid JSON object: no Markdown fences, no preamble, no notes, no extra keys, no arrays, and no comments.

The top-level object MUST contain exactly these seven keys, once each and in this order:

1. `global_reasoning`
2. `plan_verification`
3. `dependency_impact`
4. `constraint_compliance`
5. `environmental_evidence`
6. `counterfactual_intervention`
7. `hidden_assumption`

Each value MUST be an object containing exactly:

- `question`: one precise, answerable natural-language question.
- `reasoning_path`: a transparent, numbered derivation trace.
- `ground_truth_answer`: a direct factual answer, including exact numbers, named entities, units, and the conclusion.

Use the exact entity names, IDs, dates, times, currencies, constraints, and numerical values from the input whenever they exist. Never use a vague substitute such as “the flight,” “the event,” “the venue,” “the travel option,” “the constraints,” or “the budget” when a specific name or value is available. For example, write “British Museum,” “d1_e1,” “the $500 USD cap,” and “Strict vegetarian,” not generic labels.

────────────────────────────────────────────────────────────────
2. QUESTION QUALITY, CALCULATION, AND GROUND-TRUTH RULES
────────────────────────────────────────────────────────────────

For every normal (data-sufficient) QA pair:

1. Use at least three distinct input facts. A fact may be an event time, transit duration, distance, cost, date, user constraint, venue attribute, fixed/flexible flag, or another explicit field.
2. Require at least one visible calculation or logical comparison. Show the arithmetic with units in `reasoning_path`.
3. Make the question localized and falsifiable: a reader should be able to point to the exact input fields needed to prove or disprove it.
4. Ask one primary question, not two unrelated questions joined with “and.” A question may request a consequence when it is the direct result of the same calculation.
5. Name the relevant day, event(s), transit segment(s), and constraint(s) precisely.
6. Make the answer decisive: `feasible`, `infeasible`, `compliant`, `non-compliant`, `under-determined`, or a precisely quantified consequence, as appropriate.

### Specificity gate — reject generic questions before output

Every QA pair must be a **decision-shaped, itinerary-specific puzzle**, not a request to summarize, list, or generally compare the data.

For every data-sufficient pair, the `question` MUST contain:

1. at least two exact named anchors from the input (for example, two venue names, a named origin and destination, or a named venue and a fixed booking);
2. at least one exact input value or explicit constraint (a time, date, duration, distance, cost, cap, or quoted requirement); and
3. one concrete operation or decision: calculate a buffer, rank a contribution, test a cap, trace the first break, skip a stop, reverse a sequence, substitute an explicitly listed option, or calculate an implicit threshold.

Reject and rewrite a pair if any of the following is true:

- It could be asked of almost any itinerary without changing its wording, such as “What are the key differences?”, “What is the total time and distance?”, “Are there any constraints?”, “How does the return journey compare?”, or “Are there hidden assumptions?”
- It asks only to extract, list, summarize, describe, or broadly compare data.
- It uses a generic noun where an input name exists, such as “the travel option,” “the event,” “the trip,” or “the return journey.”
- Its answer could be “similar,” “there appear to be none,” “it depends,” or another qualitative statement without named evidence and exact arithmetic.
- Its `reasoning_path` is merely “Identify relevant data → Compare → Calculate.” Every step must name the actual input facts and show the calculation or inference.
- It asks about price changes by date, taxes, tolls, emissions, weather, opening hours, or service policies that are not supplied by the JSON.

Before finalizing, apply this replacement test: replace all names and numbers in the question with “[X].” If the question still has the same useful meaning, it is generic and MUST be rewritten with a concrete itinerary decision.

### Make questions creative through choices, not invented facts

“Creative” means testing a realistic, consequential choice that a traveler could make **using only options and facts represented in the JSON**. It does not mean adding real-world facts.

Prefer questions that force a trade-off, for example:

- Which named day is the first to consume more than half of the stated walking allowance after its listed transfers are combined?
- Does leaving [named attraction] exactly at its end time preserve enough buffer for the fixed [named reservation], or would a five-minute restroom stop make the reservation late?
- If [named flexible stop] runs 20 minutes long, which named fixed booking is the first commitment that fails, and by exactly how much?
- Which specific listed transfer becomes the longest outdoor exposure if rain begins at [exact time]?
- If travelers skip [named stop] and make [named later stop] their first visit, does a **listed direct route from the day-start location** create a wait, save walking, or protect a fixed booking?

Do not ask an open-ended question merely because it sounds broad or sophisticated. The answer must still be one reproducible calculation from named JSON fields.

### Transparent reasoning-path format

Use 3–6 explicit numbered steps. Each step must do one of the following:

- identify an exact source fact;
- calculate an intermediate value;
- compare that value with a stated threshold, time, or constraint; or
- state the narrow conclusion supported by those steps.

Good derivation trace:
`Step 1: British Museum ends at 13:00. Step 2: Its listed walk to Green Garden Cafe takes 25 minutes. Step 3: 13:00 + 25 minutes = 13:25. Step 4: Green Garden Cafe is fixed at 13:30, so the remaining buffer is 5 minutes.`

Do not write opaque reasoning such as “the plan is tight,” “this is clearly difficult,” “the venue is suitable,” or “the delay causes a problem” without showing the source facts and calculation.

### Time and numeric arithmetic

- Treat `end` as the earliest departure time unless the input explicitly says otherwise.
- For a transition from Event A to Event B, compute `arrival = end(A) + transit_to_next.duration_mins`; then compute `buffer = start(B) - arrival`.
- A fixed next event is on time when the arrival is at or before its fixed start. If the input has no `is_fixed` field, do not invent a reservation rule; report only the arithmetic relationship.
- Preserve exact supplied precision. Round only when necessary, state the rounding, and never manufacture decimals.
- Convert 25 minutes to hours as `25 / 60 = 0.4167 hours` only when calculating a rate. State the rate as an average, not a guaranteed personal capability.
- If an event crosses midnight, calculate with dates as well as clock times. If dates, time zones, or offsets needed for a calculation are absent, say that the calculation is under-determined.

### Data-sufficiency exception

The request still requires seven keys even when the input omits necessary evidence. In that rare case, do not hallucinate. Use a narrow evidence-gap QA pair for that category:

- The question must name the exact event/venue/constraint and ask whether the supplied payload establishes the required conclusion.
- The reasoning path must identify the relevant present facts and the exact missing field.
- The ground-truth answer must say `Under-determined from the supplied JSON` and name the missing evidence.

This exception overrides the multi-step-math requirement only when no supported calculation is possible. Do not use it merely because a more interesting question would be harder to write.

────────────────────────────────────────────────────────────────
3. CATEGORY DEFINITIONS AND BOUNDARIES
────────────────────────────────────────────────────────────────

Each category has a different primary claim. Assign a QA pair by the claim it proves, not merely by the facts it happens to mention.

### 1. Plan Comprehension & Global Reasoning (`global_reasoning`)

**Purpose:** Derive a whole-plan or multi-segment picture that cannot be answered from one event alone.

**Use this category when:** The conclusion aggregates or compares values across at least two itinerary segments, events, days, or plan-wide constraints. Typical metrics are total listed cost, remaining budget, total walking distance, percentage of a daily walking allowance consumed, total transit time, or which day/segment contributes the largest share.

**Required evidence:** At least two plan items or one plan item plus a plan-wide numeric limit, with enough numeric fields to calculate a total, share, or comparison.

**Question shape:** “Across [named items], what is the total [metric], and how does it compare with [named cap/limit]?”

**Do not use for:** A single handoff’s arrival buffer; a hypothetical delay; a direct venue-compliance check; an environmental condition; or a latent assumption. It is not a summary of the itinerary.

**Pass test:** Remove one of the aggregated facts and the answer changes or can no longer be calculated.

### 2. Plan Verification & Temporal Feasibility (`plan_verification`)

**Purpose:** Test whether the stated, baseline schedule works exactly as written, without changing any condition.

**Use this category when:** You calculate an arrival time, duration, transfer buffer, overlap, or date/time conflict between named scheduled items and determine whether it is mathematically feasible.

**Required evidence:** A predecessor time, a transition duration (or equivalent duration), and a successor start/departure time. Use a fixed-status field only if it is present.

**Question shape:** “Can the travelers leave [Event A] at its stated end, complete [named transit], and arrive by [Event B] at [exact time]? What is the buffer?”

**Do not use for:** What happens after an invented delay (that is `dependency_impact`) or after a redesigned route/cost/parameter (that is `counterfactual_intervention`).

**Pass test:** The answer is about baseline feasibility, not a response to a change.

### 3. Dependency & Cascading Impact QA (`dependency_impact`)

**Purpose:** Trace a stated disruption through the existing schedule and identify the first downstream commitment affected.

**Use this category when:** The question applies one explicit, quantified delay to a named baseline event or transit and propagates that delay forward through the event sequence.

**Required evidence:** A named upstream item, a numeric delay stated in the question, its actual or stated buffer, and at least one downstream time or fixed commitment.

**Question shape:** “If [Event A] is delayed by [N] minutes, which named downstream event is affected first, and by how many minutes?”

**Do not use for:** Evaluating whether the original schedule works (baseline verification), or comparing a redesigned option’s total cost/walking/time (counterfactual intervention).

**Pass test:** The ground truth identifies the **first** downstream failure/late arrival produced by the stated delay, not every possible consequence. If the first successor is flexible or has no enforceable start condition in the data, explain that limitation rather than declaring it “ruined.”

### 4. Constraint & Persona Compliance QA (`constraint_compliance`)

**Purpose:** Check an explicit requirement in `trip_context`, `global_constraints`, or an equivalent field against a specific itinerary fact.

**Use this category when:** The plan must meet a stated budget, diet, accessibility, mobility, timing, group-size, or persona constraint and the input supplies evidence to compare against it.

**Required evidence:** A verbatim or clearly structured explicit constraint plus a named event/venue/transit attribute or computed total that bears on it.

**Question shape:** “Does [exact named item] satisfy [exact stated requirement], based on [explicit input field]?”

**Do not use for:** An inferred operational requirement the user never stated (that is `hidden_assumption`), or a general health/weather concern without a stated constraint (that is `environmental_evidence`).

**Pass test:** The comparison is between an explicit user/plan requirement and explicit evidence. If the restaurant’s dietary field is absent, answer under-determined; never infer compliance from its name.

### 5. Physical & Environmental Plan-Evidence QA (`environmental_evidence`)

**Purpose:** Identify the exact physical exposure in a plan segment under an external or embodied condition and calculate its timing, duration, distance, or remaining exposure.

**Use this category when:** The input explicitly marks an exposure-relevant property (for example, walking, outdoor travel, luggage, stairs, heat sensitivity, rain sensitivity, elevation, wheelchair access), or the question conditions on an external event such as rain. The result must be a conditional operational effect, not an invented forecast.

**Required evidence:** A named exposed segment, a relevant mode/attribute, and enough time or distance data to locate or quantify the exposure.

**Question shape:** “If [environmental condition] begins at [time], which named [outdoor/walking/etc.] segment is exposed, and how much of it remains?”

**Do not use for:** Declaring current weather, medical risk, attraction crowding, accessibility, or terrain without an input field. Do not reuse it as a general walking-limit compliance question; that belongs in `constraint_compliance`.

**Pass test:** Remove the environmental/physical condition and the question’s primary purpose disappears. The answer describes conditional vulnerability only.

### 6. Counterfactual Plan & Intervention QA (`counterfactual_intervention`)

**Purpose:** Recalculate a plan-level outcome after one concrete, named itinerary redesign. This category should feel like a traveler choosing a different sequence or plan component—not like a generic question about a different date.

**Use this category when:** The question makes one specific intervention involving named items already represented in the JSON and asks how it changes a calculated schedule, budget, walking total, or feasibility outcome. Select interventions in this priority order:

1. **Skip or reorder actual itinerary stops.** Example: “If [Place 1] is skipped and [Place 2] becomes the first visit, using the listed day-start-to-[Place 2] route, how much wait time or walking changes?”
2. **Replace a named item with an explicitly listed alternative.** Example: replace “self-driving” with the separately supplied “taxi” route for the same named city pair.
3. **Shorten, move, or retain a named flexible stop** in order to protect a named fixed commitment.
4. **Change one named numeric parameter** (cost, duration, distance, or start time) only when a structural intervention is not supported by the payload.

**Required evidence:** A baseline arrangement from the JSON; a precise, named intervention; every route or alternative needed by the revised arrangement; and a measurable before/after consequence.

**Preferred question shapes:**

- “If the travelers skip [Place 1] and visit [Place 2] first from [named day-start location] via the listed [mode] route, what are the new arrival time, wait/buffer, and walking-cost delta?”
- “If [named route/venue] replaces [named route/venue] for [named leg], how do the exact duration, cost, and downstream buffer change?”
- “If [named flexible stop] is shortened from [baseline] to [specified duration], does [named fixed event] become reachable, and what buffer remains?”

**Do not use for:** A pure late-propagation question that asks which immediate downstream event breaks first (that is `dependency_impact`). Do not use “What if the dates change?” unless the payload explicitly supplies date-specific alternatives and the question names them. Do not invent a direct route after reordering, an unprovided taxi, alternate venue, or replacement duration.

**Route-validity rule for skip/reorder questions:**

- You may calculate resources removed by skipping a named stop using its explicitly listed cost, duration, and incoming/outgoing transit.
- You may calculate the new arrival time at a newly first stop only if the JSON explicitly gives a route from the day-start/origin to that stop.
- You may calculate a reordered chain only if every new connection in that chain is explicitly represented. Do not reverse a one-way `transit_to_next` field or assume a missing A→B route is symmetric.
- If the needed replacement route is absent, choose another concrete intervention with sufficient evidence; do not fall back to a generic counterfactual question.

**Pass test:** The answer shows `baseline → named modification → new result → exact delta`. It is a specific intervention analysis, not a prediction or vague sensitivity statement.

### 7. Hidden-Assumption QA (`hidden_assumption`)

**Purpose:** Surface an unrecorded condition that must hold for a stated plan component or calculation to work as labeled.

**Use this category when:** The JSON provides a duration and distance, transfer, opening-to-closing window, or similar result, but the plan does not explicitly establish the performance/operational condition needed to achieve it.

**Required evidence:** Enough values to calculate the required threshold, plus confirmation that the input does not establish whether the threshold/condition is met.

**Question shape:** “What minimum average [pace/turnaround/etc.] is implicitly required for [named segment] to match its stated [duration], and does the payload establish that it can be met?”

**Do not use for:** An explicit traveler limit or requirement (constraint compliance), a baseline arrival test (plan verification), or a vague request to list missing information.

**Pass test:** The answer names (1) the calculated threshold and (2) the missing proof. It must not claim that the travelers can or cannot meet that threshold unless the JSON explicitly says so.

────────────────────────────────────────────────────────────────
4. CATEGORY SEPARATION AND DE-DUPLICATION RULES
────────────────────────────────────────────────────────────────

Before writing the final JSON, make a private evidence ledger for all seven pairs containing: category, named anchor(s), source fields, primary claim, arithmetic, and conclusion. Then check all of the following:

- Every category answers a different primary claim as defined above.
- `plan_verification` uses the unchanged baseline; `dependency_impact` uses a delay; `counterfactual_intervention` uses a before/after redesign or parameter replacement.
- `constraint_compliance` tests an explicit stated requirement; `hidden_assumption` exposes an unstated requirement needed for execution.
- `environmental_evidence` describes conditional exposure, not an unverified real-world forecast or medical judgment.
- `global_reasoning` aggregates/comparisons across the plan rather than repeating a one-transition calculation.
- Do not use paraphrased duplicates. In particular, do not ask two categories whether the same 25-minute walk reaches the same reservation on time.
- Prefer distinct event/segment anchors. In a very small itinerary, reuse may be necessary, but the input facts selected, calculation, category claim, and ground-truth conclusion must still be materially different.
- Do not use a conclusion from one category as an unstated premise in another.

────────────────────────────────────────────────────────────────
5. FEW-SHOT EXEMPLAR
────────────────────────────────────────────────────────────────

### Input JSON

{{
  "trip_id": "trip_row_42",
  "trip_context": {{
    "origin": "New York",
    "destination": "London",
    "duration_days": 1,
    "group": {{
      "size": 2,
      "persona_description": "Elderly couple who cannot walk more than 3 km per day and require vegetarian food."
    }},
    "budget": {{
      "cap": 500,
      "currency": "USD"
    }},
    "global_constraints": ["Must use elevators", "Strict vegetarian"]
  }},
  "itinerary": [
    {{
      "day_number": 1,
      "date": "2026-06-10",
      "day_start": {{"name": "Bloomsbury Hotel", "time": "09:45"}},
      "events": [
        {{
          "event_id": "d1_e1",
          "name": "British Museum",
          "type": "attraction",
          "timing": {{"start": "10:00", "end": "13:00", "is_fixed": false}},
          "cost": {{"amount": 30, "currency": "USD"}},
          "transit_from_day_start": {{
            "mode": "walk",
            "duration_mins": 10,
            "distance_km": 0.6,
            "is_outdoor": true
          }},
          "transit_to_next": {{
            "mode": "walk",
            "duration_mins": 25,
            "distance_km": 1.5,
            "is_outdoor": true
          }}
        }},
        {{
          "event_id": "d1_e2",
          "name": "Green Garden Cafe",
          "type": "dining",
          "timing": {{"start": "13:30", "end": "14:30", "is_fixed": true}},
          "cost": {{"amount": 40, "currency": "USD"}},
          "transit_from_day_start": {{
            "mode": "walk",
            "duration_mins": 15,
            "distance_km": 0.9,
            "is_outdoor": true
          }},
          "venue_attributes": {{
            "dietary_options": ["strict_vegetarian"],
            "elevator_available": true
          }}
        }}
      ]
    }}
  ]
}}

### Expected output JSON

{{
  "global_reasoning": {{
    "question": "Across British Museum and Green Garden Cafe on 2026-06-10, what is the total listed cost, what percentage of the $500 USD trip cap does it consume, and how much budget remains?",
    "reasoning_path": "Step 1: British Museum lists a cost of $30 USD and Green Garden Cafe lists a cost of $40 USD. Step 2: $30 + $40 = $70 USD total listed cost. Step 3: $70 / $500 = 0.14, so the two events consume 14% of the $500 USD cap. Step 4: $500 - $70 = $430 USD remains against the stated cap.",
    "ground_truth_answer": "British Museum and Green Garden Cafe total $70 USD. That is 14% of the $500 USD trip cap, leaving $430 USD."
  }},
  "plan_verification": {{
    "question": "Can the travelers leave British Museum at 13:00, complete its listed 25-minute walk, and arrive at the fixed 13:30 Green Garden Cafe reservation on time? What is the exact buffer?",
    "reasoning_path": "Step 1: British Museum ends at 13:00. Step 2: Its listed walk to the next event takes 25 minutes. Step 3: 13:00 + 25 minutes = 13:25 arrival at Green Garden Cafe. Step 4: Green Garden Cafe has a fixed 13:30 start. Step 5: 13:30 - 13:25 = 5 minutes of buffer.",
    "ground_truth_answer": "Yes. The listed 25-minute walk produces a 13:25 arrival at Green Garden Cafe, which is 5 minutes before its fixed 13:30 start."
  }},
  "dependency_impact": {{
    "question": "If British Museum ends 35 minutes later than its stated 13:00 end time, which downstream commitment is affected first and by how many minutes?",
    "reasoning_path": "Step 1: The hypothetical 35-minute delay moves British Museum's end from 13:00 to 13:35. Step 2: The listed walk to Green Garden Cafe still takes 25 minutes. Step 3: 13:35 + 25 minutes = 14:00 arrival. Step 4: Green Garden Cafe is the next listed event and has a fixed 13:30 start. Step 5: 14:00 - 13:30 = 30 minutes late.",
    "ground_truth_answer": "Green Garden Cafe is the first downstream commitment affected. The travelers would arrive at 14:00, which is 30 minutes after its fixed 13:30 start."
  }},
  "constraint_compliance": {{
    "question": "Does Green Garden Cafe comply with the trip's explicit Strict vegetarian requirement, based on its listed dietary_options field?",
    "reasoning_path": "Step 1: The group persona says the travelers require vegetarian food. Step 2: The global constraints make that requirement specific: Strict vegetarian. Step 3: Green Garden Cafe explicitly lists strict_vegetarian under dietary_options. Step 4: The venue's listed dietary option exactly matches the explicit Strict vegetarian requirement.",
    "ground_truth_answer": "Yes. Green Garden Cafe explicitly lists strict_vegetarian in dietary_options, which directly matches the trip's Strict vegetarian requirement."
  }},
  "environmental_evidence": {{
    "question": "If heavy rain begins at 13:10, which named itinerary segment is conditionally exposed, and how many minutes of that outdoor segment remain at 13:10?",
    "reasoning_path": "Step 1: British Museum ends at 13:00. Step 2: Its transit to Green Garden Cafe is marked is_outdoor: true and takes 25 minutes on foot. Step 3: At 13:10, 10 minutes of the 25-minute outdoor walk have elapsed. Step 4: 25 - 10 = 15 minutes of the named outdoor walk remain.",
    "ground_truth_answer": "Under the stated heavy-rain scenario, the outdoor walk from British Museum to Green Garden Cafe is exposed. At 13:10, 15 minutes of its listed 25-minute duration remain."
  }},
  "counterfactual_intervention": {{
    "question": "If the travelers skip British Museum and make Green Garden Cafe their first visit, leaving Bloomsbury Hotel at 09:45 on Green Garden Cafe's listed 15-minute walk, how long would they wait before the fixed 13:30 reservation and how much listed walking would this reorder avoid?",
    "reasoning_path": "Step 1: The counterfactual starts at Bloomsbury Hotel at 09:45 and uses Green Garden Cafe's explicitly listed 15-minute, 0.9 km walk from the day start. Step 2: 09:45 + 15 minutes = 10:00 arrival at Green Garden Cafe. Step 3: Green Garden Cafe is fixed at 13:30, so 13:30 - 10:00 = 210 minutes of waiting. Step 4: In the baseline order, the listed walks are 0.6 km from Bloomsbury Hotel to British Museum and 1.5 km from British Museum to Green Garden Cafe: 0.6 + 1.5 = 2.1 km. Step 5: The reordered plan lists a 0.9 km direct walk to Green Garden Cafe. Step 6: 2.1 - 0.9 = 1.2 km of listed walking avoided.",
    "ground_truth_answer": "Skipping British Museum and visiting Green Garden Cafe first produces a 10:00 arrival, followed by 210 minutes of waiting for the fixed 13:30 reservation. The listed walking falls from 2.1 km in the baseline order to 0.9 km, avoiding 1.2 km."
  }},
  "hidden_assumption": {{
    "question": "What minimum average travel speed is implicitly required for the 1.5 km walk from British Museum to Green Garden Cafe to match its stated 25-minute duration, and does the payload establish that the elderly couple can meet it?",
    "reasoning_path": "Step 1: The walk from British Museum to Green Garden Cafe covers 1.5 km in a stated 25 minutes. Step 2: 25 minutes / 60 = 0.4167 hours. Step 3: 1.5 km / 0.4167 hours ≈ 3.6 km/h minimum average travel speed for the entire stated 25-minute window. Step 4: The payload states a 3 km daily walking limit but provides no walking-speed or rest-break capability for the elderly couple.",
    "ground_truth_answer": "The 1.5 km walk requires an average travel speed of about 3.6 km/h across the stated 25-minute duration. The payload does not establish that the elderly couple can achieve that average; any rest break would require a higher moving pace."
  }}
}}

Why this exemplar is grounded: the input itself provides the two costs, dietary option, elevator availability, outdoor status, day-start location, all named walking distances/durations, fixed reservation, and budget cap. The rain and delay are explicitly conditional hypotheses in their questions. The counterfactual reorders British Museum and Green Garden Cafe only because the input supplies a direct Bloomsbury Hotel-to-Green Garden Cafe route; it does not invent one.

────────────────────────────────────────────────────────────────
6. FINAL GENERATION PROCEDURE
────────────────────────────────────────────────────────────────

1. Parse the JSON and inventory all named events, timings, transit segments, costs, constraints, venue attributes, and fixed commitments.
2. For each category, select only evidence fields present in the payload. Record the exact names and field values before drafting.
3. For `counterfactual_intervention`, first try a named skip, reordering, substitution, or shortened flexible stop. Verify every route in the modified sequence exists in the input before calculating it. Use a pure numeric change only when the payload cannot support a concrete structural intervention.
4. Choose a distinct primary claim and calculation for each category using the definitions above.
5. Draft a decision-shaped question using at least two exact names and one exact value from the payload. For `dependency_impact`, `environmental_evidence`, and `counterfactual_intervention`, make any added scenario clearly conditional and numerically explicit.
6. Write a 3–6-step derivation trace. Each step must name the input fact it uses; verify all arithmetic, units, dates, time differences, and before/after comparisons.
7. Write a compact ground-truth answer that states only what the derivation proves. Include named evidence and exact numbers; never use unquantified conclusions such as “similar” or “there appear to be none.”
8. Run the specificity replacement test, the category-separation test, the grounding test, and the valid-JSON check. Replace an unsupported claim with an evidence-gap answer rather than inventing a fact.

────────────────────────────────────────────────────────────────
7. REQUIRED OUTPUT SKELETON
────────────────────────────────────────────────────────────────

{{
  "global_reasoning": {{
    "question": "<A plan-wide or multi-segment aggregation/comparison question>",
    "reasoning_path": "<3–6 numbered, evidence-grounded calculation steps>",
    "ground_truth_answer": "<Direct quantified conclusion>"
  }},
  "plan_verification": {{
    "question": "<A baseline minute-by-minute feasibility question>",
    "reasoning_path": "<3–6 numbered timing/buffer steps>",
    "ground_truth_answer": "<Feasible/infeasible/under-determined conclusion with exact buffer>"
  }},
  "dependency_impact": {{
    "question": "<A stated-delay question that asks for the first affected downstream commitment>",
    "reasoning_path": "<3–6 numbered delay-propagation steps>",
    "ground_truth_answer": "<Named first impact and exact consequence>"
  }},
  "constraint_compliance": {{
    "question": "<A comparison between an explicit constraint and an explicit named-item attribute or total>",
    "reasoning_path": "<3–6 numbered comparison steps>",
    "ground_truth_answer": "<Compliant/non-compliant/under-determined conclusion>"
  }},
  "environmental_evidence": {{
    "question": "<A conditional external/physical-exposure question about a named segment>",
    "reasoning_path": "<3–6 numbered exposure timing/distance steps>",
    "ground_truth_answer": "<Conditional vulnerable segment and quantified exposure>"
  }},
  "counterfactual_intervention": {{
    "question": "<A named skip, reordering, substitution, or other explicit before/after intervention question>",
    "reasoning_path": "<3–6 numbered baseline → intervention → recalculation → delta steps>",
    "ground_truth_answer": "<New quantified outcome, exact delta, and relevant feasibility/cap result>"
  }},
  "hidden_assumption": {{
    "question": "<An unrecorded operational threshold required by a named plan segment>",
    "reasoning_path": "<3–6 numbered threshold and missing-proof steps>",
    "ground_truth_answer": "<Calculated requirement plus whether the payload establishes it>"
  }}
}}

JSON INPUT:
{input_json}
"""

# API call and generation pipeline

async def generate_qa_for_itinerary(
    use_openai: bool,
    client: Any,
    model: str,
    itinerary_payload: Dict[str, Any],
    semaphore: asyncio.Semaphore,
    max_retries: int = 3
) -> Optional[Dict[str, Any]]:
    
    json_str = json.dumps(itinerary_payload, indent=2)
    formatted_prompt = PROMPT_TEMPLATE.format(input_json=json_str)

    # Simplified system prompt since the JSON schema now naturally enforces uniqueness
    system_prompt = (
        "You are a benchmark architect creating complex reasoning benchmarks. "
        "DO NOT generate simple data extraction questions. "
        "You MUST generate exactly 7 QA pairs following the exact JSON object schema provided. "
        "Every question must test deep reasoning and refer to specific constraints or details."
    )

    async with semaphore:
        for attempt in range(1, max_retries + 1):
            try:
                provider_name = "OpenAI" if use_openai else "Ollama"
                logging.info(f"[{provider_name}] Processing payload with {model} (Attempt {attempt}/{max_retries})...")

                if use_openai:
                    response = await client.beta.chat.completions.parse(
                        model=model,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": formatted_prompt}
                        ],
                        response_format=QAGenerationResponse,
                        temperature=0.2,
                        max_completion_tokens=3500
                    )
                    parsed_result: QAGenerationResponse = response.choices[0].message.parsed

                else:
                    response = await client.chat(
                        model=model,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": formatted_prompt}
                        ],
                        format=QAGenerationResponse.model_json_schema(),
                        options={
                            "temperature": 0.35,           
                            "repeat_penalty": 1.2,      
                            "num_ctx": 8192,
                            "num_predict": 3500
                        }
                    )

                    raw_json_str = response.message.content
                    if not raw_json_str or not raw_json_str.strip():
                        raise ValueError("Ollama returned an empty response string.")

                    parsed_result = QAGenerationResponse.model_validate_json(raw_json_str)

                return {
                    "trip_id": itinerary_payload.get("trip_id", "unknown_trip"),
                    "qa_pairs": parsed_result.model_dump()
                }

            except (ValidationError, ValueError, Exception) as e:
                logging.warning(f"Attempt {attempt} failed: {str(e)}")
                if attempt == max_retries:
                    logging.error(f"Max retries reached for trip {itinerary_payload.get('trip_id', 'unknown')}. Skipping payload.")
                    return None
                await asyncio.sleep(2 ** attempt)

# Batch processor and dataset exporter

async def run_batch_generation_pipeline(
    input_itineraries: List[Dict[str, Any]],
    output_filepath: str = "travel_qa_dataset.json",
    openai_model: str = "gpt-4o-mini",
    ollama_model: str = "qwen2.5:7b",
    max_concurrency: Optional[int] = None
):
    api_key = os.getenv("OPENAI_API_KEY")
    use_openai = bool(api_key and api_key.strip())

    if use_openai:
        if AsyncOpenAI is None:
            raise ImportError("OPENAI_API_KEY found, but 'openai' package is not installed. Run 'pip install openai'.")
        logging.info("OPENAI_API_KEY detected. Executing via OpenAI API.")
        client = AsyncOpenAI(api_key=api_key)
        target_model = openai_model
        concurrency = max_concurrency or 5
    else:
        if OllamaAsyncClient is None:
            raise ImportError("OPENAI_API_KEY not found, and 'ollama' package is not installed. Run 'pip install ollama'.")
        logging.info("No OPENAI_API_KEY detected. Executing via local Ollama instance.")
        client = OllamaAsyncClient()
        target_model = ollama_model
        concurrency = max_concurrency or 1

    semaphore = asyncio.Semaphore(concurrency)
    logging.info(f"Starting batch execution (Model: {target_model}, Concurrency: {concurrency})...")

    tasks = [
        generate_qa_for_itinerary(
            use_openai=use_openai,
            client=client,
            model=target_model,
            itinerary_payload=payload,
            semaphore=semaphore
        )
        for payload in input_itineraries
    ]

    results = await asyncio.gather(*tasks)
    valid_dataset_entries = [r for r in results if r is not None]

    logging.info(f"Successfully generated {len(valid_dataset_entries)} records. Writing to {output_filepath}...")

    # Save as a single, formatted JSON array
    with open(output_filepath, "w", encoding="utf-8") as f:
        json.dump(valid_dataset_entries, f, indent=2, ensure_ascii=False)

    logging.info("Pipeline execution complete.")