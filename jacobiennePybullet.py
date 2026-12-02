#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Dec  2 10:22:43 2026

@author: taix
"""
#################################################
# INPUT:
#    Id du robot : robot_id
#    configuration q : joint_pos
#    repère lié au dernir corps du robot: end_eff_index
#
# RETURN: la matrice J 6x6

def getJacobian(robot_id, joint_pos,end_eff_index):
    eeState = p.getLinkState(robot_id, end_eff_index)
    link_trn, link_rot, com_trn, com_rot, frame_pos, frame_rot = eeState
    zero_vec = [0.0] * len(joint_pos)
    jac_t, jac_r = p.calculateJacobian(robot_id, end_eff_index, com_trn, list(joint_pos), zero_vec, zero_vec)
    J_t = np.asarray(jac_t)
    J_r = np.asarray(jac_r)
    J = np.concatenate((J_t, J_r), axis=0)
 
    return J

