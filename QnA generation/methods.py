from pydantic import BaseModel, Field

class QAPair(BaseModel):
    question: str = Field(..., description="Complex multi-step reasoning question.")
    reasoning_path: str = Field(..., description="Step-by-step logic deriving the answer.")
    ground_truth_answer: str = Field(..., description="Direct factual answer.")

class QAGenerationResponse(BaseModel):
    global_reasoning: QAPair = Field(..., description="Plan Comprehension & Global Reasoning")
    plan_verification: QAPair = Field(..., description="Plan Verification & Temporal Feasibility")
    dependency_impact: QAPair = Field(..., description="Dependency & Cascading Impact QA")
    constraint_compliance: QAPair = Field(..., description="Constraint & Persona Compliance QA")
    environmental_evidence: QAPair = Field(..., description="Physical & Environmental Plan-Evidence QA")
    counterfactual_intervention: QAPair = Field(..., description="Counterfactual Plan & Intervention QA")
    hidden_assumption: QAPair = Field(..., description="Hidden-Assumption QA")