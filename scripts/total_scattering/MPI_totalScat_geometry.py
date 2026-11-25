
import argparse
import inspect
import re

from scipy.spatial.transform import Rotation
from Cinema.Prompt import PromptMPI
from Cinema.Prompt.geo import Transformation3D, Volume
from Cinema.Prompt.gun import UniModeratorGun
from Cinema.Prompt.scorer import TOFHelper, WlSpectrumHelper
from Cinema.Prompt.solid import Box, Tube

"""
CSNS MPI spectrometer, translated from MPI_totalScat_geometry.gdml.
Lengths are in mm. Placement angles below are the GDML values in degrees.
"""

MATERIALS = {
    'B4C': 'B4C.ncmat',
    'Al': "physics=ncrystal;nccfg='Al_sg225.ncmat'",
    'Universe': 'freegas::H1/1e-26kgm3',
    'He3_20bar': 'freegas::He/2.69122kgm3/He_is_He3',
    'HeavyWater': "physics=ncrystal;nccfg='LiquidHeavyWaterD2O_T293.6K.ncmat';scatter_bias=1.0",
    'LightWater': "physics=ncrystal;nccfg='LiquidWaterH2O_T293.6K.ncmat';scatter_bias=1.0",
    'V': "physics=ncrystal;nccfg='V_sg229.ncmat'",
    'IdealScatter': 'physics=idealElaScat;xs_barn=5.1;density_per_aa3=0.0723244;scatter_bias=1',
}


def make_solids(): #Lengths are in mm

    return {
        'WorldBox': Box(15000.0, 15000.0, 32500.0),
        'Foil': Box(0.05, 50.0, 362.0),
        'Collimator': Tube(318.0, 418.0, 362.0, 0.0, 360.0),
        'SampleStick': Tube(0.0, 4.7658, 15.02, 0.0, 360.0), #size of Idealised scatter Stick
        'SampleHolder': Tube(4.4758, 4.7658, 30.0, 0.0, 360.0),
        'MonitorIn': Box(25.0, 25.0, 0.5),
        'Module300_L': Box(12.7, 105.6, 150.0),
        'Module300_G': Box(150.0, 105.6, 12.7),
        'Module500_L': Box(12.7, 105.6, 250.0),
        'Module500_G': Box(250.0, 105.6, 12.7),
        'Tube300': Tube(0.0, 12.7, 150.0, 0.0, 360.0),
        'Tube300_Wall': Tube(12.2, 12.7, 150.0, 0.0, 360.0),
        'Tube300_He': Tube(0.0, 12.2, 150.0, 0.0, 360.0),
        'Tube500': Tube(0.0, 12.7, 250.0, 0.0, 360.0),
        'Tube500_Wall': Tube(12.2, 12.7, 250.0, 0.0, 360.0),
        'Tube500_He': Tube(0.0, 12.2, 250.0, 0.0, 360.0),
    }


# (logical volume, solid, material)
VOLUME_DEFINITIONS = (
    ('LV_Tube_SampleStick', 'SampleStick', 'IdealScatter'),
    ('LV_Tube_SampleHolder', 'SampleHolder', 'V'),
    ('LV_MonitorIn', 'MonitorIn', 'Universe'),
    ('LV_Tube300_He', 'Tube300_He', 'He3_20bar'),
    ('LV_Tube300_Wall', 'Tube300_Wall', 'Al'),
    ('LV_Tube300', 'Tube300', 'Universe'),
    ('LV_Tube500_He', 'Tube500_He', 'He3_20bar'),
    ('LV_Tube500_Wall', 'Tube500_Wall', 'Al'),
    ('LV_Tube500', 'Tube500', 'Universe'),
    ('LV_Box_Module300_L', 'Module300_L', 'Universe'),
    ('LV_Box_Module500_L', 'Module500_L', 'Universe'),
    ('LV_Box_Module300', 'Module300_G', 'Universe'),
    ('LV_Box_Module500', 'Module500_G', 'Universe'),
    ('LV_Foil', 'Foil', 'B4C'),
    ('LV_Collimator', 'Collimator', 'Universe'),
    ('WorldVol', 'WorldBox', 'Universe'),
)


# Each row: placement name, child logical volume, position (x,y,z) mm, rot_angles (gx,gy,gz) deg.
# One list per parent. Daughters of a reused logical volume are defined once.
PLACEMENTS = {
    'LV_Tube300': (
        ('LV_Tube300_Wall', 'LV_Tube300_Wall', (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        ('LV_Tube300_He', 'LV_Tube300_He', (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ),
    'LV_Tube500': (
        ('LV_Tube500_Wall', 'LV_Tube500_Wall', (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        ('LV_Tube500_He', 'LV_Tube500_He', (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ),
    'LV_Box_Module300_L': (
        ('LV_Tube300_1', 'LV_Tube300', (0.0, -92.4, 0.0), (0.0, 0.0, 0.0)),
        ('LV_Tube300_2', 'LV_Tube300', (0.0, -66.0, 0.0), (0.0, 0.0, 0.0)),
        ('LV_Tube300_3', 'LV_Tube300', (0.0, -39.6, 0.0), (0.0, 0.0, 0.0)),
        ('LV_Tube300_4', 'LV_Tube300', (0.0, -13.2, 0.0), (0.0, 0.0, 0.0)),
        ('LV_Tube300_5', 'LV_Tube300', (0.0, 13.2, 0.0), (0.0, 0.0, 0.0)),
        ('LV_Tube300_6', 'LV_Tube300', (0.0, 39.6, 0.0), (0.0, 0.0, 0.0)),
        ('LV_Tube300_7', 'LV_Tube300', (0.0, 66.0, 0.0), (0.0, 0.0, 0.0)),
        ('LV_Tube300_8', 'LV_Tube300', (0.0, 92.4, 0.0), (0.0, 0.0, 0.0)),
    ),
    'LV_Box_Module500_L': (
        ('LV_Tube500_1', 'LV_Tube500', (0.0, -92.4, 0.0), (0.0, 0.0, 0.0)),
        ('LV_Tube500_2', 'LV_Tube500', (0.0, -66.0, 0.0), (0.0, 0.0, 0.0)),
        ('LV_Tube500_3', 'LV_Tube500', (0.0, -39.6, 0.0), (0.0, 0.0, 0.0)),
        ('LV_Tube500_4', 'LV_Tube500', (0.0, -13.2, 0.0), (0.0, 0.0, 0.0)),
        ('LV_Tube500_5', 'LV_Tube500', (0.0, 13.2, 0.0), (0.0, 0.0, 0.0)),
        ('LV_Tube500_6', 'LV_Tube500', (0.0, 39.6, 0.0), (0.0, 0.0, 0.0)),
        ('LV_Tube500_7', 'LV_Tube500', (0.0, 66.0, 0.0), (0.0, 0.0, 0.0)),
        ('LV_Tube500_8', 'LV_Tube500', (0.0, 92.4, 0.0), (0.0, 0.0, 0.0)),
    ),
    'LV_Box_Module300': (
        ('Module300_Local', 'LV_Box_Module300_L', (0.0, 0.0, 0.0), (0.0, 90.0, 0.0)),
    ),
    'LV_Box_Module500': (
        ('Module500_Local', 'LV_Box_Module500_L', (0.0, 0.0, 0.0), (0.0, 90.0, 0.0)),
    ),
    'LV_Collimator': (
        ('LV_Foil_Left001', 'LV_Foil', (-57.5679, 363.4693, 0.0), (0.0, 0.0, -9.0)),
        ('LV_Foil_Left002', 'LV_Foil', (-67.0627, 361.8378, 0.0), (0.0, 0.0, -10.5)),
        ('LV_Foil_Left003', 'LV_Foil', (-76.5115, 359.9583, 0.0), (0.0, 0.0, -12.0)),
        ('LV_Foil_Left004', 'LV_Foil', (-85.9079, 357.8321, 0.0), (0.0, 0.0, -13.5)),
        ('LV_Foil_Left005', 'LV_Foil', (-95.2454, 355.4607, 0.0), (0.0, 0.0, -15.0)),
        ('LV_Foil_Left006', 'LV_Foil', (-104.5176, 352.8457, 0.0), (0.0, 0.0, -16.5)),
        ('LV_Foil_Left007', 'LV_Foil', (-113.7183, 349.9888, 0.0), (0.0, 0.0, -18.0)),
        ('LV_Foil_Left008', 'LV_Foil', (-122.8409, 346.8921, 0.0), (0.0, 0.0, -19.5)),
        ('LV_Foil_Left009', 'LV_Foil', (-131.8794, 343.5576, 0.0), (0.0, 0.0, -21.0)),
        ('LV_Foil_Left010', 'LV_Foil', (-140.8275, 339.9877, 0.0), (0.0, 0.0, -22.5)),
        ('LV_Foil_Left011', 'LV_Foil', (-149.6791, 336.1847, 0.0), (0.0, 0.0, -24.0)),
        ('LV_Foil_Left012', 'LV_Foil', (-158.4281, 332.1514, 0.0), (0.0, 0.0, -25.5)),
        ('LV_Foil_Left013', 'LV_Foil', (-167.0685, 327.8904, 0.0), (0.0, 0.0, -27.0)),
        ('LV_Foil_Left014', 'LV_Foil', (-175.5944, 323.4047, 0.0), (0.0, 0.0, -28.5)),
        ('LV_Foil_Left015', 'LV_Foil', (-184.0, 318.6973, 0.0), (0.0, 0.0, -30.0)),
        ('LV_Foil_Left016', 'LV_Foil', (-192.2795, 313.7716, 0.0), (0.0, 0.0, -31.5)),
        ('LV_Foil_Left017', 'LV_Foil', (-200.4272, 308.6308, 0.0), (0.0, 0.0, -33.0)),
        ('LV_Foil_Left018', 'LV_Foil', (-208.4375, 303.2784, 0.0), (0.0, 0.0, -34.5)),
        ('LV_Foil_Left019', 'LV_Foil', (-216.305, 297.7183, 0.0), (0.0, 0.0, -36.0)),
        ('LV_Foil_Left020', 'LV_Foil', (-224.0242, 291.954, 0.0), (0.0, 0.0, -37.5)),
        ('LV_Foil_Left021', 'LV_Foil', (-231.5899, 285.9897, 0.0), (0.0, 0.0, -39.0)),
        ('LV_Foil_Left022', 'LV_Foil', (-238.9969, 279.8294, 0.0), (0.0, 0.0, -40.5)),
        ('LV_Foil_Left023', 'LV_Foil', (-246.2401, 273.4773, 0.0), (0.0, 0.0, -42.0)),
        ('LV_Foil_Left024', 'LV_Foil', (-253.3145, 266.9378, 0.0), (0.0, 0.0, -43.5)),
        ('LV_Foil_Left025', 'LV_Foil', (-260.2153, 260.2153, 0.0), (0.0, 0.0, -45.0)),
        ('LV_Foil_Left026', 'LV_Foil', (-266.9378, 253.3145, 0.0), (0.0, 0.0, -46.5)),
        ('LV_Foil_Left027', 'LV_Foil', (-273.4773, 246.2401, 0.0), (0.0, 0.0, -48.0)),
        ('LV_Foil_Left028', 'LV_Foil', (-279.8294, 238.9969, 0.0), (0.0, 0.0, -49.5)),
        ('LV_Foil_Left029', 'LV_Foil', (-285.9897, 231.5899, 0.0), (0.0, 0.0, -51.0)),
        ('LV_Foil_Left030', 'LV_Foil', (-291.954, 224.0242, 0.0), (0.0, 0.0, -52.5)),
        ('LV_Foil_Left031', 'LV_Foil', (-297.7183, 216.305, 0.0), (0.0, 0.0, -54.0)),
        ('LV_Foil_Left032', 'LV_Foil', (-303.2784, 208.4375, 0.0), (0.0, 0.0, -55.5)),
        ('LV_Foil_Left033', 'LV_Foil', (-308.6308, 200.4272, 0.0), (0.0, 0.0, -57.0)),
        ('LV_Foil_Left034', 'LV_Foil', (-313.7716, 192.2795, 0.0), (0.0, 0.0, -58.5)),
        ('LV_Foil_Left035', 'LV_Foil', (-318.6973, 184.0, 0.0), (0.0, 0.0, -60.0)),
        ('LV_Foil_Left036', 'LV_Foil', (-323.4047, 175.5944, 0.0), (0.0, 0.0, -61.5)),
        ('LV_Foil_Left037', 'LV_Foil', (-327.8904, 167.0685, 0.0), (0.0, 0.0, -63.0)),
        ('LV_Foil_Left038', 'LV_Foil', (-332.1514, 158.4281, 0.0), (0.0, 0.0, -64.5)),
        ('LV_Foil_Left039', 'LV_Foil', (-336.1847, 149.6791, 0.0), (0.0, 0.0, -66.0)),
        ('LV_Foil_Left040', 'LV_Foil', (-339.9877, 140.8275, 0.0), (0.0, 0.0, -67.5)),
        ('LV_Foil_Left041', 'LV_Foil', (-343.5576, 131.8794, 0.0), (0.0, 0.0, -69.0)),
        ('LV_Foil_Left042', 'LV_Foil', (-346.8921, 122.8409, 0.0), (0.0, 0.0, -70.5)),
        ('LV_Foil_Left043', 'LV_Foil', (-349.9888, 113.7183, 0.0), (0.0, 0.0, -72.0)),
        ('LV_Foil_Left044', 'LV_Foil', (-352.8457, 104.5176, 0.0), (0.0, 0.0, -73.5)),
        ('LV_Foil_Left045', 'LV_Foil', (-355.4607, 95.2454, 0.0), (0.0, 0.0, -75.0)),
        ('LV_Foil_Left046', 'LV_Foil', (-357.8321, 85.9079, 0.0), (0.0, 0.0, -76.5)),
        ('LV_Foil_Left047', 'LV_Foil', (-359.9583, 76.5115, 0.0), (0.0, 0.0, -78.0)),
        ('LV_Foil_Left048', 'LV_Foil', (-361.8378, 67.0627, 0.0), (0.0, 0.0, -79.5)),
        ('LV_Foil_Left049', 'LV_Foil', (-363.4693, 57.5679, 0.0), (0.0, 0.0, -81.0)),
        ('LV_Foil_Left050', 'LV_Foil', (-364.8517, 48.0336, 0.0), (0.0, 0.0, -82.5)),
        ('LV_Foil_Left051', 'LV_Foil', (-365.9841, 38.4665, 0.0), (0.0, 0.0, -84.0)),
        ('LV_Foil_Left052', 'LV_Foil', (-366.8656, 28.8729, 0.0), (0.0, 0.0, -85.5)),
        ('LV_Foil_Left053', 'LV_Foil', (-367.4957, 19.2596, 0.0), (0.0, 0.0, -87.0)),
        ('LV_Foil_Left054', 'LV_Foil', (-367.8739, 9.6331, 0.0), (0.0, 0.0, -88.5)),
        ('LV_Foil_Left055', 'LV_Foil', (-368.0, 0.0, 0.0), (0.0, 0.0, -90.0)),
        ('LV_Foil_Left056', 'LV_Foil', (-367.8739, -9.6331, 0.0), (0.0, 0.0, -91.5)),
        ('LV_Foil_Left057', 'LV_Foil', (-367.4957, -19.2596, 0.0), (0.0, 0.0, -93.0)),
        ('LV_Foil_Left058', 'LV_Foil', (-366.8656, -28.8729, 0.0), (0.0, 0.0, -94.5)),
        ('LV_Foil_Left059', 'LV_Foil', (-365.9841, -38.4665, 0.0), (0.0, 0.0, -96.0)),
        ('LV_Foil_Left060', 'LV_Foil', (-364.8517, -48.0336, 0.0), (0.0, 0.0, -97.5)),
        ('LV_Foil_Left061', 'LV_Foil', (-363.4693, -57.5679, 0.0), (0.0, 0.0, -99.0)),
        ('LV_Foil_Left062', 'LV_Foil', (-361.8378, -67.0627, 0.0), (0.0, 0.0, -100.5)),
        ('LV_Foil_Left063', 'LV_Foil', (-359.9583, -76.5115, 0.0), (0.0, 0.0, -102.0)),
        ('LV_Foil_Left064', 'LV_Foil', (-357.8321, -85.9079, 0.0), (0.0, 0.0, -103.5)),
        ('LV_Foil_Left065', 'LV_Foil', (-355.4607, -95.2454, 0.0), (0.0, 0.0, -105.0)),
        ('LV_Foil_Left066', 'LV_Foil', (-352.8457, -104.5176, 0.0), (0.0, 0.0, -106.5)),
        ('LV_Foil_Left067', 'LV_Foil', (-349.9888, -113.7183, 0.0), (0.0, 0.0, -108.0)),
        ('LV_Foil_Left068', 'LV_Foil', (-346.8921, -122.8409, 0.0), (0.0, 0.0, -109.5)),
        ('LV_Foil_Left069', 'LV_Foil', (-343.5576, -131.8794, 0.0), (0.0, 0.0, -111.0)),
        ('LV_Foil_Left070', 'LV_Foil', (-339.9877, -140.8275, 0.0), (0.0, 0.0, -112.5)),
        ('LV_Foil_Left071', 'LV_Foil', (-336.1847, -149.6791, 0.0), (0.0, 0.0, -114.0)),
        ('LV_Foil_Left072', 'LV_Foil', (-332.1514, -158.4281, 0.0), (0.0, 0.0, -115.5)),
        ('LV_Foil_Left073', 'LV_Foil', (-327.8904, -167.0685, 0.0), (0.0, 0.0, -117.0)),
        ('LV_Foil_Left074', 'LV_Foil', (-323.4047, -175.5944, 0.0), (0.0, 0.0, -118.5)),
        ('LV_Foil_Left075', 'LV_Foil', (-318.6973, -184.0, 0.0), (0.0, 0.0, -120.0)),
        ('LV_Foil_Left076', 'LV_Foil', (-313.7716, -192.2795, 0.0), (0.0, 0.0, -121.5)),
        ('LV_Foil_Left077', 'LV_Foil', (-308.6308, -200.4272, 0.0), (0.0, 0.0, -123.0)),
        ('LV_Foil_Left078', 'LV_Foil', (-303.2784, -208.4375, 0.0), (0.0, 0.0, -124.5)),
        ('LV_Foil_Left079', 'LV_Foil', (-297.7183, -216.305, 0.0), (0.0, 0.0, -126.0)),
        ('LV_Foil_Left080', 'LV_Foil', (-291.954, -224.0242, 0.0), (0.0, 0.0, -127.5)),
        ('LV_Foil_Left081', 'LV_Foil', (-285.9897, -231.5899, 0.0), (0.0, 0.0, -129.0)),
        ('LV_Foil_Left082', 'LV_Foil', (-279.8294, -238.9969, 0.0), (0.0, 0.0, -130.5)),
        ('LV_Foil_Left083', 'LV_Foil', (-273.4773, -246.2401, 0.0), (0.0, 0.0, -132.0)),
        ('LV_Foil_Left084', 'LV_Foil', (-266.9378, -253.3145, 0.0), (0.0, 0.0, -133.5)),
        ('LV_Foil_Left085', 'LV_Foil', (-260.2153, -260.2153, 0.0), (0.0, 0.0, -135.0)),
        ('LV_Foil_Left086', 'LV_Foil', (-253.3145, -266.9378, 0.0), (0.0, 0.0, -136.5)),
        ('LV_Foil_Left087', 'LV_Foil', (-246.2401, -273.4773, 0.0), (0.0, 0.0, -138.0)),
        ('LV_Foil_Left088', 'LV_Foil', (-238.9969, -279.8294, 0.0), (0.0, 0.0, -139.5)),
        ('LV_Foil_Left089', 'LV_Foil', (-231.5899, -285.9897, 0.0), (0.0, 0.0, -141.0)),
        ('LV_Foil_Left090', 'LV_Foil', (-224.0242, -291.954, 0.0), (0.0, 0.0, -142.5)),
        ('LV_Foil_Left091', 'LV_Foil', (-216.305, -297.7183, 0.0), (0.0, 0.0, -144.0)),
        ('LV_Foil_Left092', 'LV_Foil', (-208.4375, -303.2784, 0.0), (0.0, 0.0, -145.5)),
        ('LV_Foil_Left093', 'LV_Foil', (-200.4272, -308.6308, 0.0), (0.0, 0.0, -147.0)),
        ('LV_Foil_Left094', 'LV_Foil', (-192.2795, -313.7716, 0.0), (0.0, 0.0, -148.5)),
        ('LV_Foil_Left095', 'LV_Foil', (-184.0, -318.6973, 0.0), (0.0, 0.0, -150.0)),
        ('LV_Foil_Left096', 'LV_Foil', (-175.5944, -323.4047, 0.0), (0.0, 0.0, -151.5)),
        ('LV_Foil_Left097', 'LV_Foil', (-167.0685, -327.8904, 0.0), (0.0, 0.0, -153.0)),
        ('LV_Foil_Left098', 'LV_Foil', (-158.4281, -332.1514, 0.0), (0.0, 0.0, -154.5)),
        ('LV_Foil_Left099', 'LV_Foil', (-149.6791, -336.1847, 0.0), (0.0, 0.0, -156.0)),
        ('LV_Foil_Left100', 'LV_Foil', (-140.8275, -339.9877, 0.0), (0.0, 0.0, -157.5)),
        ('LV_Foil_Left101', 'LV_Foil', (-131.8794, -343.5576, 0.0), (0.0, 0.0, -159.0)),
        ('LV_Foil_Lef0102', 'LV_Foil', (-122.8409, -346.8921, 0.0), (0.0, 0.0, -160.5)),
        ('LV_Foil_Left103', 'LV_Foil', (-113.7183, -349.9888, 0.0), (0.0, 0.0, -162.0)),
        ('LV_Foil_Left104', 'LV_Foil', (-104.5176, -352.8457, 0.0), (0.0, 0.0, -163.5)),
        ('LV_Foil_Left105', 'LV_Foil', (-95.2454, -355.4607, 0.0), (0.0, 0.0, -165.0)),
        ('LV_Foil_Left106', 'LV_Foil', (-85.9079, -357.8321, 0.0), (0.0, 0.0, -166.5)),
        ('LV_Foil_Left107', 'LV_Foil', (-76.5115, -359.9583, 0.0), (0.0, 0.0, -168.0)),
        ('LV_Foil_Left108', 'LV_Foil', (-67.0627, -361.8378, 0.0), (0.0, 0.0, -169.5)),
        ('LV_Foil_Left109', 'LV_Foil', (-57.5679, -363.4693, 0.0), (0.0, 0.0, -171.0)),
        ('LV_Foil_Left110', 'LV_Foil', (-48.0336, -364.8517, 0.0), (0.0, 0.0, -172.5)),
        ('LV_Foil_Left111', 'LV_Foil', (-38.4665, -365.9841, 0.0), (0.0, 0.0, -174.0)),
        ('LV_Foil_Right001', 'LV_Foil', (57.5679, 363.4693, 0.0), (0.0, 0.0, 9.0)),
        ('LV_Foil_Right002', 'LV_Foil', (67.0627, 361.8378, 0.0), (0.0, 0.0, 10.5)),
        ('LV_Foil_Right003', 'LV_Foil', (76.5115, 359.9583, 0.0), (0.0, 0.0, 12.0)),
        ('LV_Foil_Right004', 'LV_Foil', (85.9079, 357.8321, 0.0), (0.0, 0.0, 13.5)),
        ('LV_Foil_Right005', 'LV_Foil', (95.2454, 355.4607, 0.0), (0.0, 0.0, 15.0)),
        ('LV_Foil_Right006', 'LV_Foil', (104.5176, 352.8457, 0.0), (0.0, 0.0, 16.5)),
        ('LV_Foil_Right007', 'LV_Foil', (113.7183, 349.9888, 0.0), (0.0, 0.0, 18.0)),
        ('LV_Foil_Right008', 'LV_Foil', (122.8409, 346.8921, 0.0), (0.0, 0.0, 19.5)),
        ('LV_Foil_Right009', 'LV_Foil', (131.8794, 343.5576, 0.0), (0.0, 0.0, 21.0)),
        ('LV_Foil_Right010', 'LV_Foil', (140.8275, 339.9877, 0.0), (0.0, 0.0, 22.5)),
        ('LV_Foil_Right011', 'LV_Foil', (149.6791, 336.1847, 0.0), (0.0, 0.0, 24.0)),
        ('LV_Foil_Right012', 'LV_Foil', (158.4281, 332.1514, 0.0), (0.0, 0.0, 25.5)),
        ('LV_Foil_Right013', 'LV_Foil', (167.0685, 327.8904, 0.0), (0.0, 0.0, 27.0)),
        ('LV_Foil_Right014', 'LV_Foil', (175.5944, 323.4047, 0.0), (0.0, 0.0, 28.5)),
        ('LV_Foil_Right015', 'LV_Foil', (184.0, 318.6973, 0.0), (0.0, 0.0, 30.0)),
        ('LV_Foil_Right016', 'LV_Foil', (192.2795, 313.7716, 0.0), (0.0, 0.0, 31.5)),
        ('LV_Foil_Right017', 'LV_Foil', (200.4272, 308.6308, 0.0), (0.0, 0.0, 33.0)),
        ('LV_Foil_Right018', 'LV_Foil', (208.4375, 303.2784, 0.0), (0.0, 0.0, 34.5)),
        ('LV_Foil_Right019', 'LV_Foil', (216.305, 297.7183, 0.0), (0.0, 0.0, 36.0)),
        ('LV_Foil_Right020', 'LV_Foil', (224.0242, 291.954, 0.0), (0.0, 0.0, 37.5)),
        ('LV_Foil_Right021', 'LV_Foil', (231.5899, 285.9897, 0.0), (0.0, 0.0, 39.0)),
        ('LV_Foil_Right022', 'LV_Foil', (238.9969, 279.8294, 0.0), (0.0, 0.0, 40.5)),
        ('LV_Foil_Right023', 'LV_Foil', (246.2401, 273.4773, 0.0), (0.0, 0.0, 42.0)),
        ('LV_Foil_Right024', 'LV_Foil', (253.3145, 266.9378, 0.0), (0.0, 0.0, 43.5)),
        ('LV_Foil_Right025', 'LV_Foil', (260.2153, 260.2153, 0.0), (0.0, 0.0, 45.0)),
        ('LV_Foil_Right026', 'LV_Foil', (266.9378, 253.3145, 0.0), (0.0, 0.0, 46.5)),
        ('LV_Foil_Right027', 'LV_Foil', (273.4773, 246.2401, 0.0), (0.0, 0.0, 48.0)),
        ('LV_Foil_Right028', 'LV_Foil', (279.8294, 238.9969, 0.0), (0.0, 0.0, 49.5)),
        ('LV_Foil_Right029', 'LV_Foil', (285.9897, 231.5899, 0.0), (0.0, 0.0, 51.0)),
        ('LV_Foil_Right030', 'LV_Foil', (291.954, 224.0242, 0.0), (0.0, 0.0, 52.5)),
        ('LV_Foil_Right031', 'LV_Foil', (297.7183, 216.305, 0.0), (0.0, 0.0, 54.0)),
        ('LV_Foil_Right032', 'LV_Foil', (303.2784, 208.4375, 0.0), (0.0, 0.0, 55.5)),
        ('LV_Foil_Right033', 'LV_Foil', (308.6308, 200.4272, 0.0), (0.0, 0.0, 57.0)),
        ('LV_Foil_Right034', 'LV_Foil', (313.7716, 192.2795, 0.0), (0.0, 0.0, 58.5)),
        ('LV_Foil_Right035', 'LV_Foil', (318.6973, 184.0, 0.0), (0.0, 0.0, 60.0)),
        ('LV_Foil_Right036', 'LV_Foil', (323.4047, 175.5944, 0.0), (0.0, 0.0, 61.5)),
        ('LV_Foil_Right037', 'LV_Foil', (327.8904, 167.0685, 0.0), (0.0, 0.0, 63.0)),
        ('LV_Foil_Right038', 'LV_Foil', (332.1514, 158.4281, 0.0), (0.0, 0.0, 64.5)),
        ('LV_Foil_Right039', 'LV_Foil', (336.1847, 149.6791, 0.0), (0.0, 0.0, 66.0)),
        ('LV_Foil_Right040', 'LV_Foil', (339.9877, 140.8275, 0.0), (0.0, 0.0, 67.5)),
        ('LV_Foil_Right041', 'LV_Foil', (343.5576, 131.8794, 0.0), (0.0, 0.0, 69.0)),
        ('LV_Foil_Right042', 'LV_Foil', (346.8921, 122.8409, 0.0), (0.0, 0.0, 70.5)),
        ('LV_Foil_Right043', 'LV_Foil', (349.9888, 113.7183, 0.0), (0.0, 0.0, 72.0)),
        ('LV_Foil_Right044', 'LV_Foil', (352.8457, 104.5176, 0.0), (0.0, 0.0, 73.5)),
        ('LV_Foil_Right045', 'LV_Foil', (355.4607, 95.2454, 0.0), (0.0, 0.0, 75.0)),
        ('LV_Foil_Right046', 'LV_Foil', (357.8321, 85.9079, 0.0), (0.0, 0.0, 76.5)),
        ('LV_Foil_Right047', 'LV_Foil', (359.9583, 76.5115, 0.0), (0.0, 0.0, 78.0)),
        ('LV_Foil_Right048', 'LV_Foil', (361.8378, 67.0627, 0.0), (0.0, 0.0, 79.5)),
        ('LV_Foil_Right049', 'LV_Foil', (363.4693, 57.5679, 0.0), (0.0, 0.0, 81.0)),
        ('LV_Foil_Right050', 'LV_Foil', (364.8517, 48.0336, 0.0), (0.0, 0.0, 82.5)),
        ('LV_Foil_Right051', 'LV_Foil', (365.9841, 38.4665, 0.0), (0.0, 0.0, 84.0)),
        ('LV_Foil_Right052', 'LV_Foil', (366.8656, 28.8729, 0.0), (0.0, 0.0, 85.5)),
        ('LV_Foil_Right053', 'LV_Foil', (367.4957, 19.2596, 0.0), (0.0, 0.0, 87.0)),
        ('LV_Foil_Right054', 'LV_Foil', (367.8739, 9.6331, 0.0), (0.0, 0.0, 88.5)),
        ('LV_Foil_Right055', 'LV_Foil', (368.0, 0.0, 0.0), (0.0, 0.0, 90.0)),
        ('LV_Foil_Right056', 'LV_Foil', (367.8739, -9.6331, 0.0), (0.0, 0.0, 91.5)),
        ('LV_Foil_Right057', 'LV_Foil', (367.4957, -19.2596, 0.0), (0.0, 0.0, 93.0)),
        ('LV_Foil_Right058', 'LV_Foil', (366.8656, -28.8729, 0.0), (0.0, 0.0, 94.5)),
        ('LV_Foil_Right059', 'LV_Foil', (365.9841, -38.4665, 0.0), (0.0, 0.0, 96.0)),
        ('LV_Foil_Right060', 'LV_Foil', (364.8517, -48.0336, 0.0), (0.0, 0.0, 97.5)),
        ('LV_Foil_Right061', 'LV_Foil', (363.4693, -57.5679, 0.0), (0.0, 0.0, 99.0)),
        ('LV_Foil_Right062', 'LV_Foil', (361.8378, -67.0627, 0.0), (0.0, 0.0, 100.5)),
        ('LV_Foil_Right063', 'LV_Foil', (359.9583, -76.5115, 0.0), (0.0, 0.0, 102.0)),
        ('LV_Foil_Right064', 'LV_Foil', (357.8321, -85.9079, 0.0), (0.0, 0.0, 103.5)),
        ('LV_Foil_Right065', 'LV_Foil', (355.4607, -95.2454, 0.0), (0.0, 0.0, 105.0)),
        ('LV_Foil_Right066', 'LV_Foil', (352.8457, -104.5176, 0.0), (0.0, 0.0, 106.5)),
        ('LV_Foil_Right067', 'LV_Foil', (349.9888, -113.7183, 0.0), (0.0, 0.0, 108.0)),
        ('LV_Foil_Right068', 'LV_Foil', (346.8921, -122.8409, 0.0), (0.0, 0.0, 109.5)),
        ('LV_Foil_Right069', 'LV_Foil', (343.5576, -131.8794, 0.0), (0.0, 0.0, 111.0)),
        ('LV_Foil_Right070', 'LV_Foil', (339.9877, -140.8275, 0.0), (0.0, 0.0, 112.5)),
        ('LV_Foil_Right071', 'LV_Foil', (336.1847, -149.6791, 0.0), (0.0, 0.0, 114.0)),
        ('LV_Foil_Right072', 'LV_Foil', (332.1514, -158.4281, 0.0), (0.0, 0.0, 115.5)),
        ('LV_Foil_Right073', 'LV_Foil', (327.8904, -167.0685, 0.0), (0.0, 0.0, 117.0)),
        ('LV_Foil_Right074', 'LV_Foil', (323.4047, -175.5944, 0.0), (0.0, 0.0, 118.5)),
        ('LV_Foil_Right075', 'LV_Foil', (318.6973, -184.0, 0.0), (0.0, 0.0, 120.0)),
        ('LV_Foil_Right076', 'LV_Foil', (313.7716, -192.2795, 0.0), (0.0, 0.0, 121.5)),
        ('LV_Foil_Right077', 'LV_Foil', (308.6308, -200.4272, 0.0), (0.0, 0.0, 123.0)),
        ('LV_Foil_Right078', 'LV_Foil', (303.2784, -208.4375, 0.0), (0.0, 0.0, 124.5)),
        ('LV_Foil_Right079', 'LV_Foil', (297.7183, -216.305, 0.0), (0.0, 0.0, 126.0)),
        ('LV_Foil_Right080', 'LV_Foil', (291.954, -224.0242, 0.0), (0.0, 0.0, 127.5)),
        ('LV_Foil_Right081', 'LV_Foil', (285.9897, -231.5899, 0.0), (0.0, 0.0, 129.0)),
        ('LV_Foil_Right082', 'LV_Foil', (279.8294, -238.9969, 0.0), (0.0, 0.0, 130.5)),
        ('LV_Foil_Right083', 'LV_Foil', (273.4773, -246.2401, 0.0), (0.0, 0.0, 132.0)),
        ('LV_Foil_Right084', 'LV_Foil', (266.9378, -253.3145, 0.0), (0.0, 0.0, 133.5)),
        ('LV_Foil_Right085', 'LV_Foil', (260.2153, -260.2153, 0.0), (0.0, 0.0, 135.0)),
        ('LV_Foil_Right086', 'LV_Foil', (253.3145, -266.9378, 0.0), (0.0, 0.0, 136.5)),
        ('LV_Foil_Right087', 'LV_Foil', (246.2401, -273.4773, 0.0), (0.0, 0.0, 138.0)),
        ('LV_Foil_Right088', 'LV_Foil', (238.9969, -279.8294, 0.0), (0.0, 0.0, 139.5)),
        ('LV_Foil_Right089', 'LV_Foil', (231.5899, -285.9897, 0.0), (0.0, 0.0, 141.0)),
        ('LV_Foil_Right090', 'LV_Foil', (224.0242, -291.954, 0.0), (0.0, 0.0, 142.5)),
        ('LV_Foil_Right091', 'LV_Foil', (216.305, -297.7183, 0.0), (0.0, 0.0, 144.0)),
        ('LV_Foil_Right092', 'LV_Foil', (208.4375, -303.2784, 0.0), (0.0, 0.0, 145.5)),
        ('LV_Foil_Right093', 'LV_Foil', (200.4272, -308.6308, 0.0), (0.0, 0.0, 147.0)),
        ('LV_Foil_Right094', 'LV_Foil', (192.2795, -313.7716, 0.0), (0.0, 0.0, 148.5)),
        ('LV_Foil_Right095', 'LV_Foil', (184.0, -318.6973, 0.0), (0.0, 0.0, 150.0)),
        ('LV_Foil_Right096', 'LV_Foil', (175.5944, -323.4047, 0.0), (0.0, 0.0, 151.5)),
        ('LV_Foil_Right097', 'LV_Foil', (167.0685, -327.8904, 0.0), (0.0, 0.0, 153.0)),
        ('LV_Foil_Right098', 'LV_Foil', (158.4281, -332.1514, 0.0), (0.0, 0.0, 154.5)),
        ('LV_Foil_Right099', 'LV_Foil', (149.6791, -336.1847, 0.0), (0.0, 0.0, 156.0)),
        ('LV_Foil_Right100', 'LV_Foil', (140.8275, -339.9877, 0.0), (0.0, 0.0, 157.5)),
        ('LV_Foil_Right101', 'LV_Foil', (131.8794, -343.5576, 0.0), (0.0, 0.0, 159.0)),
        ('LV_Foil_Right102', 'LV_Foil', (122.8409, -346.8921, 0.0), (0.0, 0.0, 160.5)),
        ('LV_Foil_Right103', 'LV_Foil', (113.7183, -349.9888, 0.0), (0.0, 0.0, 162.0)),
        ('LV_Foil_Right104', 'LV_Foil', (104.5176, -352.8457, 0.0), (0.0, 0.0, 163.5)),
        ('LV_Foil_Right105', 'LV_Foil', (95.2454, -355.4607, 0.0), (0.0, 0.0, 165.0)),
        ('LV_Foil_Right106', 'LV_Foil', (85.9079, -357.8321, 0.0), (0.0, 0.0, 166.5)),
        ('LV_Foil_Right0107', 'LV_Foil', (76.5115, -359.9583, 0.0), (0.0, 0.0, 168.0)),
        ('LV_Foil_Right108', 'LV_Foil', (67.0627, -361.8378, 0.0), (0.0, 0.0, 169.5)),
        ('LV_Foil_Right109', 'LV_Foil', (57.5679, -363.4693, 0.0), (0.0, 0.0, 171.0)),
        ('LV_Foil_Right110', 'LV_Foil', (48.0336, -364.8517, 0.0), (0.0, 0.0, 172.5)),
        ('LV_Foil_Right111', 'LV_Foil', (38.4665, -365.9841, 0.0), (0.0, 0.0, 174.0)),
    ),
    'WorldVol': (
        ('LV_Tube_SampleStick', 'LV_Tube_SampleStick', (0.0, 0.0, 0.0), (-90.0, 0.0, 0.0)),
        ('LV_Tube_SampleHolder', 'LV_Tube_SampleHolder', (0.0, 0.0, 0.0), (-90.0, 0.0, 0.0)),
        ('LV_MonitorIn', 'LV_MonitorIn', (0.0, 0.0, -457.0), (0.0, 0.0, 0.0)),
        ('module10701', 'LV_Box_Module300', (-363.9888, -321.0, -1226.2908), (180.0, 0.0, 180.0)),
        ('module10702', 'LV_Box_Module300', (-363.9888, -107.0, -1226.2908), (-180.0, 0.0, 180.0)),
        ('module10703', 'LV_Box_Module300', (-363.9888, 107.0, -1226.2908), (-180.0, 0.0, 180.0)),
        ('module10704', 'LV_Box_Module300', (-363.9888, 321.0, -1226.2908), (-180.0, 0.0, 180.0)),
        ('module10801', 'LV_Box_Module300', (363.9888, -321.0, -1226.2908), (180.0, 0.0, 180.0)),
        ('module10802', 'LV_Box_Module300', (363.9888, -107.0, -1226.2908), (-180.0, 0.0, 180.0)),
        ('module10803', 'LV_Box_Module300', (363.9888, 107.0, -1226.2908), (-180.0, 0.0, 180.0)),
        ('module10804', 'LV_Box_Module300', (363.9888, 321.0, -1226.2908), (-180.0, 0.0, 180.0)),
        ('module10602', 'LV_Box_Module500', (-852.42935, -107.0, -813.33845), (-180.0, 46.3443, -180.0)),
        ('module10603', 'LV_Box_Module500', (-852.42935, 107.0, -813.33845), (-180.0, 46.3443, -180.0)),
        ('module10902', 'LV_Box_Module500', (852.42935, -107.0, -813.33845), (-180.0, -46.3443, -180.0)),
        ('module10903', 'LV_Box_Module500', (852.42935, 107.0, -813.33845), (-180.0, -46.3443, -180.0)),
        ('module10502', 'LV_Box_Module500', (-1097.44135, -473.1892, -40.9817), (-113.0365, 58.26, -116.5654)),
        ('module10503', 'LV_Box_Module500', (-1162.48405, -214.0, -56.72595), (180.0, 76.3927, 180.0)),
        ('module10504', 'LV_Box_Module500', (-1162.48405, 0.0, -56.72595), (-180.0, 76.3927, 180.0)),
        ('module10505', 'LV_Box_Module500', (-1162.48405, 214.0, -56.72595), (-180.0, 76.3927, 180.0)),
        ('module11002', 'LV_Box_Module500', (1097.4414, -473.1892, -40.9817), (-113.0365, -58.26, 116.5653)),
        ('module11003', 'LV_Box_Module500', (1162.48405, -214.0, -56.72595), (180.0, -76.3927, 180.0)),
        ('module11004', 'LV_Box_Module500', (1162.48405, 0.0, -56.72595), (-180.0, -76.3927, 180.0)),
        ('module11005', 'LV_Box_Module500', (1162.48405, 214.0, -56.72595), (-180.0, -76.3927, 180.0)),
        ('module10403', 'LV_Box_Module500', (-1259.68, -214.0, 771.1368), (0.0, 90.0, 0.0)),
        ('module10404', 'LV_Box_Module500', (-1259.68, 0.0, 771.1368), (0.0, 90.0, 0.0)),
        ('module10405', 'LV_Box_Module500', (-1259.68, 214.0, 771.1368), (0.0, 90.0, 0.0)),
        ('module11105', 'LV_Box_Module500', (1259.68, 214.0, 771.1368), (0.0, -90.0, 0.0)),
        ('module10303', 'LV_Box_Module500', (-1143.28635, -107.0, 1564.77325), (-0.0, 74.0341, -0.0)),
        ('module10304', 'LV_Box_Module500', (-1143.28635, 107.0, 1564.77325), (-0.0, 74.0341, -0.0)),
        ('module11203', 'LV_Box_Module500', (1143.28635, -107.0, 1564.77325), (-0.0, -74.0341, -0.0)),
        ('module11204', 'LV_Box_Module500', (1143.28635, 107.0, 1564.77325), (-0.0, -74.0341, -0.0)),
        ('module10203', 'LV_Box_Module500', (-651.49465, -107.0, 2455.7008), (-0.0, 75.4059, -0.0)),
        ('module11303', 'LV_Box_Module500', (651.49465, -107.0, 2455.7008), (-0.0, -75.4059, -0.0)),
        ('Collimator360', 'LV_Collimator', (0.0, 0.0, 0.0), (-90.0, 0.0, 0.0)),
    ),
}


def placement_transform(position, rot_angles):
    """Child-local to parent: turn about fixed Z, Y, X, then translate."""
    gx, gy, gz = rot_angles
    # GDML angles have the opposite sign to active right-hand rotations.
    rotation = Rotation.from_euler("zyx", [-gz, -gy, -gx], degrees=True)
    return Transformation3D(*position).setSciRot(rotation)


class Beam(UniModeratorGun):
    def __init__(self):
        super().__init__(src_whz=[196, 464, -30000], slit_whz=[10, 30, -500],
                         wl_mean=1.5, wl_range=1.0)


class Simulation(PromptMPI):
    def __init__(self, seed: int = 4096):
        super().__init__(seed)
        self.makeWorld()

    def makeWorld(self):
        # 1. Create the solids and assign a solid and material to each logical volume.
        solids = make_solids()
        volumes = {name: Volume(name, solids[solid], matCfg=MATERIALS[material])
                   for name, solid, material in VOLUME_DEFINITIONS}
        
        # 2. Attach helpers using the active settings in MPI_geometry.gdml.
        wavelength_binning = (
                    {"linear": True}
                    if "linear" in inspect.signature(WlSpectrumHelper).parameters else {}
                )
        monitor_wl = WlSpectrumHelper(
                    "MonitorIn_WlSpectrum", min=0.0, max=2.5, numbin=100,
                    ptstate="ENTRY", **wavelength_binning,
                ) 
        monitor_wl.make(volumes["LV_MonitorIn"])

        # Separate names avoid registering a scorer twice. Each logical
        # volume's scorer counts all its placements (groupID defaults to 0).
        # save_scorer_results() combines the two detector tube types after simulation.
        for tube_name, volume_name in (
            ("Tube300", "LV_Tube300_He"),
            ("Tube500", "LV_Tube500_He"),
        ):
            detector_tof = TOFHelper(
                f"{tube_name}_TOF", min=0.0, max=0.03, numbin=100,
                ptstate="ABSORB",
            )
            detector_tof.make(volumes[volume_name])

            detector_wl = WlSpectrumHelper(
                f"{tube_name}_WlSpectrum", min=0.0001, max=2.5, numbin=100,
                ptstate="ABSORB", **wavelength_binning,
            )
            detector_wl.make(volumes[volume_name])

        # 3. Assemble the daughters inside each component, including detector tubes and collimator foils.
        for parent, children in PLACEMENTS.items():
            if parent == "WorldVol":
                continue
            for name, child, position, rot_angles in children:
                frame = placement_transform(position, rot_angles)
                volumes[parent].placeChild(name, volumes[child], transf=frame)

       
        # 4. Place the five instrument components in WorldVol.
        def place_in_world(name):
            child, position, rot_angles = world_placements[name]
            world.placeChild(name, volumes[child], transf=placement_transform(position, rot_angles))

        def place_detector_modules_in_world():
            for name in world_placements:
                if re.fullmatch(r"module[0-9]{5}", name):
                    place_in_world(name)
        
        world = volumes["WorldVol"]
        world_placements = {
            name: (child, position, rot_angles)
            for name, child, position, rot_angles in PLACEMENTS["WorldVol"]
        }  # Look up the world placement of each instrument component by its GDML physical name.

        place_in_world("LV_Tube_SampleStick")   # Sample
        place_in_world("LV_Tube_SampleHolder")  # Sample holder
        place_in_world("LV_MonitorIn")          # Incident monitor (scorer WlSpectrum, ENTRY)
        place_detector_modules_in_world()       # 30 Detector modules (LV_Box_Module300 or LV_Box_Module500)
        place_in_world("Collimator360")         # Collimator
        self.setWorld(world)


def save_scorer_results(simulation):
    """Save the monitor and combined detector histograms; call on every MPI rank."""
    monitor_hist = simulation.gatherHistData("MonitorIn_WlSpectrum")
    detector_histograms = []
    for quantity in ("TOF", "WlSpectrum"):
        hist300 = simulation.gatherHistData(f"Tube300_{quantity}")
        hist500 = simulation.gatherHistData(f"Tube500_{quantity}")
        detector_histograms.append((quantity, hist300, hist500))

    if simulation.rank == 0:
        monitor_hist.savefig("MonitorIn_WlSpectrum.png")
        for quantity, hist300, hist500 in detector_histograms:
            # Both tube types have identical binning for this quantity.
            # merge() adds bin weights/hits and combines statistical errors;
            # it modifies hist300 in place, so do not gather/reuse it afterward.
            hist300.merge(hist500)
            # hist300.plot(show=True,sigma=0)
            hist300.savefig(f"allDetectors_{quantity}.png")
            # hist300.save(f"allDetectors_{quantity}.h5")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-n", "--events", type=int, default=10000)
    parser.add_argument("-s", "--seed", type=int, default=4096)
    parser.add_argument("-v", "--show", action="store_true", help="Display geometry only")
    args = parser.parse_args()
    if args.events <= 0:
        parser.error("--events must be positive")
    simulation = Simulation(seed=args.seed)
    gun = Beam()
    if args.show:
        simulation.show(gun, 100)
    else:
        simulation.simulate(gun, args.events)
        save_scorer_results(simulation)


if __name__ == "__main__":
    main()
