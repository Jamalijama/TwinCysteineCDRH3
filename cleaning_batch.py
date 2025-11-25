import os
import pyrosetta

path = './AZD_wt_cut/'

for file in os.listdir(path):
    if file.endswith('AZD8895_mt_97to116.pdb'):
        pyrosetta.toolbox.cleaning.cleanATOM(path + file,\
                                             out_file=None, ext='_clean.pdb')

