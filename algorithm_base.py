class dCTAlgorithm:
    def __init__(self, dynamic_operator, projection, grad_obj_fn, obj_fn, solver, initial_params, binning=1):
        self.A = dynamic_operator
        self.y = projection
        self.grad_f = grad_obj_fn
        self.f = obj_fn
        self.solver = solver
        self.initial_params = initial_params
        self.binning = binning

    def solve(self, **solver_kwargs):
        """
        Solve the optimization problem using the provided solver and its parameters.

        Parameters
        ----------
        solver_kwargs : dict
            Additional keyword arguments specific to the solver.

        Returns
        -------
        estimated_params : np.ndarray or any
            The estimated parameters after solving.
        """

        estimated_params = self.solver(
            self.grad_f,
            x0=self.initial_params,
            **solver_kwargs
        )
        return estimated_params