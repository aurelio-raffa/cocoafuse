import os


heteroschedastic_formulation = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "stan", "heteroschedastic", "moe.stan"
)
homoschedastic_formulation = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "stan", "homoschedastic", "moe.stan"
)
