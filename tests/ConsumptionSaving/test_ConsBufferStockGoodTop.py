"""
A good top for BufferStockConsumerType's asset grid: calc_good_aXtraMax,
calc_next_gridpoint_chance and the agent's get_good_aXtraMax.
"""

import unittest
import warnings

import numpy as np

from HARK.ConsumptionSaving.ConsBufferStockModel import (
    BufferStockConsumerType,
    GoodAssetGridTop,
    calc_good_aXtraMax,
    calc_natural_borrowing_constraint,
    calc_next_gridpoint_chance,
)
from HARK.distributions import DiscreteDistribution, LogNormalTruncatedMeanOne
from HARK.utilities import next_assets_gridpoint


def make_agent(**kwds):
    params = {"verbose": 0}
    params.update(kwds)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return BufferStockConsumerType(**params)


def primitives(agent, **changes):
    """The arguments of calc_good_aXtraMax, read from an agent."""
    args = dict(
        Rfree=agent.Rfree[0],
        DiscFac=agent.DiscFac,
        CRRA=agent.CRRA,
        PermGroFac=agent.PermGroFac[0],
        UnempPrb=agent.UnempPrb,
        IncUnemp=agent.IncUnemp,
        PermShkLaw=agent.PermShkLaw,
        TranShkLaw=agent.TranShkLaw,
        aXtraMin=agent.aXtraMin,
        aXtraCount=agent.aXtraCount,
        aXtraNestFac=agent.aXtraNestFac,
        BoroCnstArt=agent.BoroCnstArt,
    )
    args.update(changes)
    return args


def simulated_chance(agent, aXtraMax, draws=400_000, seed=20261129):
    """
    The chance of reaching the next gridpoint from the top, by simulation: the
    shocks drawn from the distributions, the borrowing limit from its own formula, and
    next period's spending by the perfect foresight rule.
    """
    rng = np.random.default_rng(seed)
    R, G = agent.Rfree[0], agent.PermGroFac[0]
    APFac = (R * agent.DiscFac) ** (1.0 / agent.CRRA)
    MPCmin, hNrm = 1.0 - APFac / R, G / (R - G)
    prb, mu = agent.UnempPrb, agent.IncUnemp
    psi = np.ravel(agent.PermShkLaw.ppf(rng.random(draws)))
    theta = np.ravel(agent.TranShkLaw.ppf(rng.random(draws)))
    scale = (1.0 - prb * mu) / (1.0 - prb) if prb > 0.0 else 1.0
    xi = np.where(rng.random(draws) < prb, mu, scale * theta)
    WorstInc = mu if prb > 0.0 else float(np.ravel(agent.TranShkLaw.infimum)[0])
    limit = calc_natural_borrowing_constraint(
        R, G, WorstInc, float(np.ravel(agent.PermShkLaw.infimum)[0])
    )
    if agent.BoroCnstArt is not None:
        limit = max(limit, agent.BoroCnstArt)
    mNrm = R * (aXtraMax + limit) / (G * psi) + xi
    aNrm = mNrm - MPCmin * (mNrm + hNrm)
    aNrm_next = limit + next_assets_gridpoint(
        agent.aXtraMin, aXtraMax, agent.aXtraCount, agent.aXtraNestFac
    )
    return np.mean(aNrm >= aNrm_next)


class testGoodTopAtThePapersCalibration(unittest.TestCase):
    """The paper's calibration and distributions, on HARK's nested grid rule."""

    @classmethod
    def setUpClass(cls):
        cls.agent = make_agent(aXtraCount=96, aXtraNestFac=3)
        cls.args = primitives(cls.agent)
        cls.result = calc_good_aXtraMax(**cls.args)

    def test_the_top_from_which_the_next_gridpoint_is_out_of_reach(self):
        result = self.result
        self.assertIsInstance(result, GoodAssetGridTop)
        self.assertEqual(result.status, "found")
        self.assertEqual(result.tolerance, 0.0)
        self.assertAlmostEqual(result.aXtraMax, 747.1923, places=3)
        self.assertAlmostEqual(
            result.next_gridpoint,
            next_assets_gridpoint(self.agent.aXtraMin, result.aXtraMax, 96, 3),
        )
        # The most favorable shocks carry the consumer exactly to the next
        # gridpoint: its ratio to the top is APFac / (G PermShkMin), less what
        # the perfect foresight rule spends out of human wealth
        R, G = self.agent.Rfree[0], self.agent.PermGroFac[0]
        APFac = (R * self.agent.DiscFac) ** (1.0 / self.agent.CRRA)
        PermShkMin = float(self.agent.PermShkLaw.infimum[0])
        IncMax = float(self.agent.TranShkLaw.supremum[0]) / (1.0 - 0.005)
        reach = (
            APFac / (G * PermShkMin) * result.aXtraMax
            + APFac / R * IncMax
            - (1.0 - APFac / R) * G / (R - G)
        )
        self.assertAlmostEqual(result.next_gridpoint / reach, 1.0, places=10)

    def test_the_chance_is_positive_just_below_it_and_zero_at_every_higher_top(self):
        top = self.result.aXtraMax
        self.assertGreater(calc_next_gridpoint_chance(0.98 * top, **self.args), 0.0)
        higher = top * np.array([1.0001, 1.5, 10.0, 1e3, 1e6])
        self.assertTrue(np.all(calc_next_gridpoint_chance(higher, **self.args) == 0.0))

    def test_low_tops_pass_for_another_reason_and_are_not_good_tops(self):
        # Spending by the perfect foresight rule runs assets down from a low top
        self.assertAlmostEqual(self.result.passes_below, 11.2056, places=3)
        self.assertEqual(calc_next_gridpoint_chance(5.0, **self.args), 0.0)
        self.assertGreater(calc_next_gridpoint_chance(100.0, **self.args), 0.0)
        self.assertGreater(self.result.aXtraMax, 100.0)

    def test_a_tolerance_above_zero_lowers_the_top(self):
        result = calc_good_aXtraMax(tolerance=0.01, **self.args)
        self.assertEqual(result.status, "found")
        self.assertAlmostEqual(result.aXtraMax / 159.45, 1.0, places=3)
        chance = calc_next_gridpoint_chance(result.aXtraMax, **self.args)
        self.assertAlmostEqual(chance, 0.01, places=6)

    def test_the_chance_agrees_with_a_simulation(self):
        for top in (300.0, 100.0):
            chance = calc_next_gridpoint_chance(top, **self.args)
            self.assertGreater(chance, 1e-3)
            self.assertAlmostEqual(
                chance, simulated_chance(self.agent, top), delta=5e-4
            )

    def test_more_points_need_a_higher_top(self):
        tops = [
            calc_good_aXtraMax(**primitives(self.agent, aXtraCount=n)).aXtraMax
            for n in (60, 96, 192)
        ]
        self.assertAlmostEqual(tops[0], 79.6455, places=3)
        self.assertAlmostEqual(tops[2] / 62502.93, 1.0, places=6)
        self.assertTrue(tops[0] < tops[1] < tops[2])

    def test_a_grid_too_sparse_for_the_test_to_choose_a_top(self):
        # With HARK's default of 48 points the gaps are too wide at every top
        for tolerance in (0.0, 0.01):
            result = calc_good_aXtraMax(
                tolerance=tolerance, **primitives(self.agent, aXtraCount=48)
            )
            self.assertEqual(result.status, "every top passes")
            self.assertIsNone(result.aXtraMax)
            self.assertIn("more points", result.message)

    def test_gaps_that_widen_too_slowly(self):
        result = calc_good_aXtraMax(
            aXtraMaxLimit=1e6, **primitives(self.agent, aXtraNestFac=0)
        )
        self.assertEqual(result.status, "none below the limit")
        self.assertIsNone(result.aXtraMax)
        self.assertIsNotNone(result.passes_below)


class testGoodTopOnTheAgent(unittest.TestCase):
    def test_the_method_matches_the_function_and_changes_nothing(self):
        agent = make_agent()
        grid = np.array(agent.aXtraGrid)
        result = agent.get_good_aXtraMax()
        self.assertEqual(result, calc_good_aXtraMax(**primitives(agent)))
        # The class's default grid: 300 points, nested five times
        self.assertEqual(result.status, "found")
        self.assertAlmostEqual(result.aXtraMax / 13836.49, 1.0, places=6)
        self.assertEqual(agent.aXtraMax, 20)
        self.assertTrue(np.array_equal(agent.aXtraGrid, grid))
        self.assertEqual(
            agent.get_good_aXtraMax(tolerance=0.01),
            calc_good_aXtraMax(tolerance=0.01, **primitives(agent)),
        )

    def test_a_distribution_with_no_upper_bound_has_no_top_with_a_zero_chance(self):
        # Under the continuous expectation the class's default distribution is
        # the jumpless truncated lognormal, which has no upper bound
        agent = make_agent(IncShkExpectation="continuous")
        result = agent.get_good_aXtraMax()
        self.assertEqual(result.status, "no top has a zero chance")
        self.assertIn("transitory income has no upper bound", result.message)
        result = agent.get_good_aXtraMax(tolerance=0.01)
        self.assertEqual(result.status, "found")
        self.assertAlmostEqual(result.aXtraMax / 2119.76, 1.0, places=3)

    def test_positive_income_in_the_zero_income_event(self):
        # The borrowing limit is below zero, and the permanent shock's
        # distribution has a point mass at its infimum
        agent = make_agent(IncUnemp=0.3, aXtraCount=96, aXtraNestFac=3)
        args = primitives(agent)
        result = calc_good_aXtraMax(**args)
        self.assertEqual(result.status, "found")
        self.assertEqual(
            calc_next_gridpoint_chance(1.01 * result.aXtraMax, **args), 0.0
        )
        for top in (300.0, 100.0):
            chance = calc_next_gridpoint_chance(top, **args)
            self.assertGreater(chance, 1e-3)
            self.assertAlmostEqual(chance, simulated_chance(agent, top), delta=5e-4)

    def test_an_artificial_constraint_that_binds(self):
        agent = make_agent(UnempPrb=0.0, BoroCnstArt=0.0, aXtraCount=96, aXtraNestFac=3)
        args = primitives(agent)
        result = calc_good_aXtraMax(**args)
        self.assertEqual(result.status, "found")
        for top in (300.0, 100.0):
            chance = calc_next_gridpoint_chance(top, **args)
            self.assertGreater(chance, 1e-3)
            self.assertAlmostEqual(chance, simulated_chance(agent, top), delta=5e-4)


class testGoodTopFromOtherLaws(unittest.TestCase):
    base = dict(
        Rfree=1.04,
        DiscFac=0.96,
        CRRA=2.0,
        PermGroFac=1.03,
        UnempPrb=0.005,
        IncUnemp=0.0,
        aXtraMin=0.001,
        aXtraCount=96,
        aXtraNestFac=3,
    )

    def test_discrete_laws_are_summed_over_their_atoms(self):
        perm = DiscreteDistribution(
            np.array([0.25, 0.5, 0.25]), np.array([0.8, 1.0, 1.2])
        )
        tran = DiscreteDistribution(np.array([0.5, 0.5]), np.array([0.9, 1.1]))
        args = dict(self.base, PermShkLaw=perm, TranShkLaw=tran)
        top = 60.0
        R, G = 1.04, 1.03
        APFac = (R * 0.96) ** 0.5
        MPCmin, hNrm = 1.0 - APFac / R, G / (R - G)
        aNrm_next = next_assets_gridpoint(0.001, top, 96, 3)
        chance = 0.0
        for psi, p in zip((0.8, 1.0, 1.2), (0.25, 0.5, 0.25)):
            for xi, q in ((0.0, 0.005), (0.9 / 0.995, 0.4975), (1.1 / 0.995, 0.4975)):
                mNrm = R * top / (G * psi) + xi
                chance += p * q * (mNrm - MPCmin * (mNrm + hNrm) >= aNrm_next)
        self.assertGreater(chance, 0.0)
        self.assertAlmostEqual(calc_next_gridpoint_chance(top, **args), chance)
        self.assertEqual(calc_good_aXtraMax(**args).status, "found")

    def test_where_there_is_no_perfect_foresight_rule_it_says_why(self):
        dist = LogNormalTruncatedMeanOne.from_sd_log(0.1)
        args = dict(self.base, PermShkLaw=dist, TranShkLaw=dist)
        with self.assertRaisesRegex(ValueError, "Finite Human Wealth Condition"):
            calc_good_aXtraMax(**dict(args, Rfree=1.02))
        with self.assertRaisesRegex(ValueError, "Return Impatience Condition"):
            calc_good_aXtraMax(**dict(args, DiscFac=1.2, CRRA=0.5))
        with self.assertRaisesRegex(ValueError, "tolerance is a probability"):
            calc_good_aXtraMax(tolerance=-0.01, **args)

    def test_several_tops_at_once(self):
        dist = LogNormalTruncatedMeanOne.from_sd_log(0.1)
        args = dict(self.base, PermShkLaw=dist, TranShkLaw=dist)
        tops = np.array([5.0, 100.0, 300.0, 2000.0])
        chances = calc_next_gridpoint_chance(tops, **args)
        self.assertEqual(chances.shape, tops.shape)
        for top, chance in zip(tops, chances):
            self.assertEqual(calc_next_gridpoint_chance(float(top), **args), chance)
