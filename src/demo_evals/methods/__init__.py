# Aliased so that `demo_evals.methods.r3trace` stays the subpackage, not the module.
from demo_evals.methods.claude_code import claude_code as claude_code_method
from demo_evals.methods.dr_tulu import dr_tulu as dr_tulu_method
from demo_evals.methods.gpt_researcher import gpt_researcher as gpt_researcher_method
from demo_evals.methods.llm import llm as llm_method
from demo_evals.methods.llm_rag import llm_rag as llm_rag_method
from demo_evals.methods.openhands import openhands as openhands_method
from demo_evals.methods.r3trace import r3trace as r3trace_method

METHODS = {
    "claude-code": claude_code_method,
    "dr-tulu": dr_tulu_method,
    "gpt-researcher": gpt_researcher_method,
    "llm": llm_method,
    "llm-rag": llm_rag_method,
    "openhands": openhands_method,
    "r3trace": r3trace_method,
}
