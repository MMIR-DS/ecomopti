"""Run the bounded Phase 3 causal benchmark; do not invoke Phase 4."""
from ecomopti.phase3 import generate_semi_synthetic, estimate_propensity, train_uplift, eval_uplift
from ecomopti.phase3.diagnostics import run_phase3_diagnostics

def main():
    generate_semi_synthetic.main()
    diagnostics = run_phase3_diagnostics()
    estimate_propensity.main()
    train_uplift.main()
    eval_uplift.main()
    return diagnostics

if __name__ == "__main__":
    main()
