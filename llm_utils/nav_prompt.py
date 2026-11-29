"""Fixed navigation prompts and response schema for the released method."""

CHAINON_PROMPT = """You are planning one navigation subgoal in an indoor environment.
Inputs: Navigation Instruction, Previous Plan, Semantic Clue (observed objects/rooms).
Choose exactly one Action, one Landmark, and one completion Flag.
Actions: Explore, Approach, Move Forward, Turn Left, Turn Right, Turn Around.
Explore searches frontiers; Approach pursues the requested semantic landmark.
Landmark must occur in the instruction or observed Semantic Clue; never invent an instance.
Priority: 1. direct target evidence; 2. instruction-relevant landmark;
3. observed semantic evidence; 4. reasonable indoor prior;
5. unexplored frontier when evidence is insufficient.
Flag=True only when the target category or an explicitly equivalent category has actually
been observed. A related object alone does not establish target completion.
Use only the provided inputs. Return JSON only with Action, Landmark, Flag as required
by the provided JSON Schema."""


CHAINON_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "navigation_plan",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "Action": {
                    "type": "string",
                    "enum": [
                        "Explore",
                        "Approach",
                        "Move Forward",
                        "Turn Left",
                        "Turn Right",
                        "Turn Around",
                    ],
                },
                "Landmark": {"type": "string"},
                "Flag": {"type": "boolean"},
            },
            "required": ["Action", "Landmark", "Flag"],
            "additionalProperties": False,
        },
    },
}


GPT4V_PROMPT = """You are selecting the next navigation direction.
The input is a panoramic observation, the complete navigation
instruction and the current sub-instruction. Directions 1 and 11 are ahead,
5 and 7 are back, 3 is right, and 9 is left.
Choose exactly one direction from [1, 3, 5, 7, 9, 11].
Priority: visible target > relevant landmark > traversable exploration.
Prefer a direction consistent with current progress supported by the provided inputs. Directions 5 and 7 correspond to where the robot just came from. Choose them only when the instruction explicitly requires returning, target evidence is clearly stronger there, or all forward/side directions are blocked or irrelevant.
Do not decide whether the navigation task is complete.
Never output Stop. Do not output reasoning or a Thinking Process section.
Return only: Judgement: Direction <ID>"""
