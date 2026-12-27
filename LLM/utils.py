from ast import literal_eval
import numpy as np
from copy import deepcopy
import json
import os
PITCHES = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B']

def gct_label_to_pitches_dict(label):
    arr = literal_eval(label.replace(' ',','))
    root = PITCHES[ arr[0] ]
    pitches = [ PITCHES[ (p+arr[0])%12 ] for p in arr[2:]]
    return {
        'root': root,
        'pitches':  pitches
    }
# end gct_label_to_pitches_dict

def integrate_chord_pitches_and_frequency(gctsLabels, gctsFrequencies):
    chord_dicts = []
    for label, freq in zip( gctsLabels, gctsFrequencies ):
        tmp_chord_dict = gct_label_to_pitches_dict(label)
        tmp_chord_dict['frequency'] = float(freq)
        chord_dicts.append( tmp_chord_dict )
    return chord_dicts
# end integrate_chord_pitches_and_frequency

def numeric_mode_to_pitches(mode):
    return [ PITCHES[ m%12 ] for m in mode ]
# end numeric_mode_to_pitches

def most_frequent_transitions_per_chord(markov, num_most_freq=3):
    most_freq_dict = {}
    for row in range(markov.shape[0]):
        most_freq_dict[row] = {
            'index': (np.argsort( -markov[row,:] )[:num_most_freq]).tolist(),
            'frequency': (-np.sort( -markov[row,:] )[:num_most_freq]).tolist(),
        }
    return most_freq_dict
# end most_frequent_transitions_per_chord

def integrate_most_frequent_to_chord_dicts(chordDicts, mostFreq):
    newChordDicts = deepcopy(chordDicts)
    for k, v in mostFreq.items():
        tmp_most_freq = []
        for mf_arg, mf_freq in zip(v['index'], v['frequency']):
            d = deepcopy(chordDicts[mf_arg])
            d['frequency'] = mf_freq
            tmp_most_freq.append( d )
        newChordDicts[k]['most_frequent_transitions'] = tmp_most_freq
    return newChordDicts
# end integrate_most_frequent_to_chord_dicts

def make_mode_dict(mode):
    mode_dict = {}
    mode_dict['mode_pitches'] = numeric_mode_to_pitches(mode.mode)
    tmp_chord_dicts = [ gct_label_to_pitches_dict(l) for l in mode.gct_info.gcts_labels]
    tmp_most_freq = most_frequent_transitions_per_chord(mode.gct_info.gcts_markov)
    mode_dict['chords'] = integrate_most_frequent_to_chord_dicts(tmp_chord_dicts, tmp_most_freq)
    return mode_dict
# end make_mode_dict

def make_idiom_dict(idiom):
    idiom_dict = {'name': idiom.name}
    modes = []
    for mode in idiom.modes.values():
        modes.append( make_mode_dict(mode) )
    idiom_dict['modes'] = modes
    return idiom_dict
# end make_idiom_dict

def make_idiom_JSON(idiom, folder='idiom_JSONs'):
    idiom_dict = make_idiom_dict(idiom)
    os.makedirs(folder, exist_ok=True)
    with open(folder + '/' + idiom.name + '.json', 'w') as f:
        json.dump(idiom_dict, f)
# end make_idiom_JSON