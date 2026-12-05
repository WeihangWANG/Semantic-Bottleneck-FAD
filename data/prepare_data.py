import os
import random
from utils import *

RESIZE_SIZE = 224

def load_train_list(data_dir):
    print("Loading train data ...")
    list = []
    f = open(data_dir)  # oulu
    lines = f.readlines()

    for line in lines:
        # video
        line = line.strip().split(',')
        # list.append(line)
        # ## only real-face video
        if int(line[0]) > 0:
            list.append(line)
    return list

def load_train_list_pos(data_dir):
    print("Loading train data ...")
    list = []
    f = open(data_dir)  # oulu
    lines = f.readlines()

    for line in lines:
        # video
        line = line.strip().split(',')
        ## only real-face video
        if int(line[0]) > 0:
            list.append(line)
    return list

def load_val_list(data_dir):
    print("Loading val data ...")
    list = []
    f = open(data_dir)  # oulu
    lines = f.readlines()

    for line in lines:
        line = line.strip().split(',')
        list.append(line)
    return list

def transform_balance(train_list):
    print('balance!!!!!!!!')
    pos_list = []
    neg_list = []
    for tmp in train_list:
        if int(tmp[1]) > 0:
            pos_list.append(tmp)
        else:
            neg_list.append(tmp)

    print("# pos : ",len(pos_list))
    print("# neg : ", len(neg_list))
    return pos_list+neg_list

def divide_list(train_list):
    # print('balance!!!!!!!!')
    pos_list = []
    neg_list = []
    for tmp in train_list:
        if int(tmp[0]) > 0:
            pos_list.append(tmp)
        else:
            neg_list.append(tmp)

    # print("# pos : ",len(pos_list))
    # print("# neg : ", len(neg_list))
    return pos_list,neg_list




