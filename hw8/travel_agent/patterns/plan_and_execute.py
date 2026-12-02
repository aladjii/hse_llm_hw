from agents import Agent, TResponseInputItem
from agents.mcp import MCPServer

from travel_agent.patterns.react import create_travel_agent
from travel_agent.runner import RunStage, WorkflowAgent

_PLAN = """Plan the work needed to answer the latest travel request in context.
Return one or two ordered steps, one short instruction per line, with no
heading or Markdown. Cover every requested deliverable and use previous
answers to avoid repeating work. Group related searches into a single step.
If an essential detail is unknown and cannot be inferred or found with a tool,
make asking for that detail the only step. Do not write the final answer."""
_MAX_STEPS = 2


class PlanAndExecuteAgent(WorkflowAgent):
    async def run_workflow(
        self,
        messages: list[TResponseInputItem],
        run: RunStage,
    ) -> str:
        planner = self.clone(
            name="travel_planner", instructions=_PLAN, tools=[], mcp_servers=[]
        )
        planned = await run(planner, messages)
        steps = [
            line.strip()
            for line in str(planned.final_output).splitlines()
            if line.strip() and not line.strip().startswith("```")
        ][:_MAX_STEPS]
        if not steps:
            steps = ["Address the current travel request."]

        results: list[str] = []
        for step in steps:
            completed = "\n\n".join(results) or "None yet."
            executor = self.clone(
                instructions=(
                    f"{self.instructions}\n\n"
                    "Execute only the current step. Report verified findings "
                    "with dates, prices and source URLs, or say what is missing. "
                    "Treat previous results as evidence.\n\n"
                    f"Current step: {step}\n\n"
                    f"Previous step results:\n{completed}"
                )
            )
            result = await run(executor, messages)
            results.append(f"{step}\n{result.final_output}")

        findings = "\n\n".join(results)
        synthesizer = self.clone(
            name="travel_synthesizer",
            tools=[],
            mcp_servers=[],
            instructions=(
                f"{self.instructions}\n\n"
                "Answer the user using the completed steps as evidence. "
                "Reconcile dates and totals, retain source links and state any "
                "gaps. Ask any essential clarification the steps identified.\n\n"
                f"Completed steps:\n{findings}"
            ),
        )
        answer = await run(synthesizer, messages)
        return str(answer.final_output)


def create_plan_and_execute_agent(
    servers: list[MCPServer],
    model_name: str,
) -> Agent:
    """Create a travel agent that plans and executes a sequence of steps."""
    return create_travel_agent(
        PlanAndExecuteAgent, servers, model_name, name="travel_step_executor"
    )
