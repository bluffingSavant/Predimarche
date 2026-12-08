from enum import Enum
class JOINT(Enum):
    LPelvisAnglesX = 0
    LPelvisAnglesY = 1
    LPelvisAnglesZ = 2
    LHipAnglesX = 3
    LHipAnglesY = 4
    LHipAnglesZ = 5
    LKneeAnglesX = 6
    LKneeAnglesY = 7
    LKneeAnglesZ = 8
    LAnkleAnglesX = 9
    LAnkleAnglesY = 10
    LAnkleAnglesZ = 11
    LFootProgressAnglesX = 12
    LFootProgressAnglesY = 13
    LFootProgressAnglesZ = 14
    RPelvisAnglesX = 15
    RPelvisAnglesY = 16
    RPelvisAnglesZ = 17
    RHipAnglesX = 18
    RHipAnglesY = 19
    RHipAnglesZ = 20
    RKneeAnglesX = 21
    RKneeAnglesY = 22
    RKneeAnglesZ = 23
    RAnkleAnglesX = 24
    RAnkleAnglesY = 25
    RAnkleAnglesZ = 26
    RFootProgressAnglesX = 27
    RFootProgressAnglesY = 28
    RFootProgressAnglesZ = 29

# 0,1,2,3,4,5,6,9,14
GPS_INDICES = [0,1,2,3,4,5,6,9,14]
MGPS_INDICES = [0,1,2,3,5,6,9,14]
ANGLES_INDICES = [0,1,2,3,4,5,6,7,8,9,14]
ALL_INDICES = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14]

GPS_LEFT_ANGLES = [JOINT.LPelvisAnglesX.value,  JOINT.LPelvisAnglesY.value,     JOINT.LPelvisAnglesZ.value,
                   JOINT.LHipAnglesX.value,     JOINT.LHipAnglesY.value,        JOINT.LHipAnglesZ.value,
                   JOINT.LKneeAnglesX.value,   #          XXXXX                             XXXXX  
                   JOINT.LAnkleAnglesX.value,  #          XXXXX                             XXXXX   
                                                                                JOINT.LFootProgressAnglesZ.value]

GPS_RIGHT_ANGLES = [JOINT.RPelvisAnglesX.value,  JOINT.RPelvisAnglesY.value,     JOINT.RPelvisAnglesZ.value,
                   JOINT.RHipAnglesX.value,      JOINT.RHipAnglesY.value,        JOINT.RHipAnglesZ.value,
                   JOINT.RKneeAnglesX.value,   #          XXXXX                             XXXXX
                   JOINT.RAnkleAnglesX.value,  #          XXXXX                             XXXXX  
                                                                                JOINT.RFootProgressAnglesZ.value]

# 0,1,2,3,4,5,6,7,8,9,14
LEFT_ANGLES =  [JOINT.LPelvisAnglesX.value,     JOINT.LPelvisAnglesY.value,     JOINT.LPelvisAnglesZ.value,
                JOINT.LHipAnglesX.value,        JOINT.LHipAnglesY.value,        JOINT.LHipAnglesZ.value,
                JOINT.LKneeAnglesX.value,       JOINT.LKneeAnglesY.value,       JOINT.LKneeAnglesZ.value,
                JOINT.LAnkleAnglesX.value,  #          XXXXX                             XXXXX  
                                                                                JOINT.LFootProgressAnglesZ.value] 

RIGHT_ANGLES =  [JOINT.RPelvisAnglesX.value,     JOINT.RPelvisAnglesY.value,     JOINT.RPelvisAnglesZ.value,
                JOINT.RHipAnglesX.value,        JOINT.RHipAnglesY.value,        JOINT.RHipAnglesZ.value,
                JOINT.RKneeAnglesX.value,       JOINT.RKneeAnglesY.value,       JOINT.RKneeAnglesZ.value,
                JOINT.RAnkleAnglesX.value,  #          XXXXX                             XXXXX  
                                                                                JOINT.RFootProgressAnglesZ.value] 
ANGLE_NAMES_11 = [
        "Pelvis Ant. (X)",
        "Pelvis Inc. (Y)",
        "Pelvis Rot. (Z)",
        "Hip Flex.-Ext. (X)",
        "Hip Abd.-Add. (Y)",
        "Hip Int.-Ext. Rot. (Z)",
        "Knee Flex.-Ext. (X)", 
        "Knee Varus-Valgus (Y)", #Not Used for gps
        "Knee Int.-Ext. Rot. (Z)", #Not Used for gps
        "Ankle Dors.-Plant. (X)",
        "Foot Progression Angle (Z)"
        ]

ANGLE_NAMES_9 = [
        "Pelvis Ant.",
        "Pelvis Inc.",
        "Pelvis Rot.",
        "Hip Flex.-Ext.",
        "Hip Abd.-Add.",
        "Hip Int.-Ext. Rot.",
        "Knee Flex.-Ext.", 
        "Ankle Dors.-Plant.",
        "Foot Progression Angle"
        ]

ANGLE_NAMES_15 = [
        "Pelvis Ant. (X)",
        "Pelvis Inc. (Y)",
        "Pelvis Rot. (Z)",
        "Hip Flex.-Ext. (X)",
        "Hip Abd.-Add. (Y)",
        "Hip Int.-Ext. Rot. (Z)",
        "Knee Flex.-Ext. (X)", 
        "Knee Varus-Valgus (Y)", #Not Used for gps
        "Knee Int.-Ext. Rot. (Z)", #Not Used for gps
        "Ankle Dors.-Plant. (X)",
        "Ankle (Y)",
        "Ankle (Z)",
        "Foot (X)",
        "Foot (Y)",
        "Foot Progression Angle (Z)"
        ]