#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 27 00:13:10 2018

@author: maximoskaliakatsos-papakostas
"""

import sys
import pickle
import os
cwd = os.getcwd()
from CM_train import CM_TR_TrainingIdiom_class as tic
from CM_auxiliary import Grouping_functions as grp
# use folder of printing functions
from CM_logging import harmonisation_printer as prt

mainFolder = cwd + '/training_data/'
logging = True

for root, dirs, files in os.walk(mainFolder):
    for name in files:
        print(name)
        if name.endswith('.xml'):
            print('f: ', root.split('/')[-1])
            # check if logging is required
            if logging:
                training_log_file = cwd+'/training_logs/'+root.split('/')[-1]
                prt.initialise_log_file( training_log_file )
            idiom = tic.TrainingIdiom(root+'/', logging=logging, log_file=training_log_file)
            idiom = grp.group_gcts_of_idiom(idiom)
            # save learned idiom
            with open('trained_idioms/'+idiom.name+'.pickle', 'wb') as handle:
                pickle.dump(idiom, handle, protocol=pickle.HIGHEST_PROTOCOL)