from ._base import EPS_EQ, _RW, _round
from ._bearings import RollingElementBearing, ThrustBearing
from ._drives import DiskClutchBrake, StepConePulley
from ._gearing import GearTrain, PlanetaryGearTrain, SpeedReducer
from ._process import GasTransmission, Himmelblau, IndustrialRefrigeration
from ._springs import HelicalSpring, TensionSpring
from ._structures import PressureVessel, ThreeBarTruss, WeldedBeam

__all__ = [
    'EPS_EQ', 'PROBLEMS', '_RW', '_round', 'rwcec2020',
    'DiskClutchBrake', 'GasTransmission', 'GearTrain', 'HelicalSpring',
    'Himmelblau', 'IndustrialRefrigeration', 'PlanetaryGearTrain',
    'PressureVessel', 'RollingElementBearing', 'SpeedReducer', 'StepConePulley',
    'TensionSpring', 'ThreeBarTruss', 'ThrustBearing', 'WeldedBeam',
]

PROBLEMS = {
    'rw_speed_reducer': SpeedReducer,
    'rw_refrigeration': IndustrialRefrigeration,
    'rw_spring': TensionSpring,
    'rw_pressure_vessel': PressureVessel,
    'rw_welded_beam': WeldedBeam,
    'rw_three_bar_truss': ThreeBarTruss,
    'rw_clutch_brake': DiskClutchBrake,
    'rw_gear_train_planetary': PlanetaryGearTrain,
    'rw_step_cone_pulley': StepConePulley,
    'rw_thrust_bearing': ThrustBearing,
    'rw_rolling_bearing': RollingElementBearing,
    'rw_gas_transmission': GasTransmission,
    'rw_helical_spring': HelicalSpring,
    'rw_gear_train': GearTrain,
    'rw_himmelblau': Himmelblau,
}

def rwcec2020(n_var=None, name: str = '', **kwargs):
    '''Factory with n_var first, which is the signature the configuration loader passes to a.'''
    try:
        return PROBLEMS[name]()
    except KeyError:
        raise ValueError(f'Unknown RW-CEC2020 problem {name!r}. '
                         f'Available: {sorted(PROBLEMS)}') from None