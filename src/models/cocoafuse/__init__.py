import os


sharing_heteroschedastic_formulation = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "stan", "sharing", "heteroschedastic", "cocoafuse.stan"
)
sharing_homoschedastic_formulation = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "stan", "sharing", "homoschedastic", "cocoafuse.stan"
)

no_sharing_heteroschedastic_formulation = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "stan", "no_sharing", "heteroschedastic", "cocoafuse.stan"
)
no_sharing_homoschedastic_formulation = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "stan", "no_sharing", "homoschedastic", "cocoafuse.stan"
)
