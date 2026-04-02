import torch
import torch.nn as nn
import cv2
import torch.nn.functional as F
from torch.autograd import Variable
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.sampler import Sampler
import numpy as np
import os
import math
import argparse
import scipy as sp
import scipy.stats
import pickle
import random
import scipy.io as sio
from sklearn.decomposition import PCA
from sklearn import metrics
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.io import savemat
from sklearn import preprocessing
from sklearn.neighbors import KNeighborsClassifier
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import style
from matplotlib.colors import ListedColormap

from model.GCC_ZSDA import ZSDAModel

import time
import self_utils
from torch.utils.tensorboard import SummaryWriter
# import models
# np.random.seed(1337)
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
torch.cuda.set_device(1)
# gpuid = 0
# os.environ['CUDA_VISIBLE_DEVICES'] = '0'

Target_name = 'UP'
checkpoints_path = './ckpt_GCC/'+Target_name
log_path = './log/GCC/'+Target_name


# Select_Method = 'Seq'
Select_Method = 'Rod'
class_num = 0
IR_task, R_task = 0, 0
test_data, test_label = '', ''
if Target_name == 'UP':
    test_data = '/home/data/zhangzhiyuan/PaviaUniversity/paviaU.mat'
    test_label = '/home/data/zhangzhiyuan/PaviaUniversity/paviaU_gt.mat'
    class_num = 9
    IR_task, R_task = 5, 4
elif Target_name == "Ut":
    class_num = 9
    IR_task, R_task = 5, 4
    test_data = '/home/data/zhangzhiyuan/HyMars/Utopia.mat'
    test_label = '/home/data/zhangzhiyuan/HyMars/Utopia_gt.mat'
elif Target_name == "MS":
    class_num = 6
    IR_task, R_task = 4, 2
    test_data = '/home/data/zhangzhiyuan/HyMars/cube.mat'
    test_label = '/home/data/zhangzhiyuan/HyMars/lab.mat'
elif Target_name == "PC":
    class_num = 9
    IR_task, R_task = 5, 4
    test_data = '/home/data/zhangzhiyuan/paviaCenter/pavia.mat'
    test_label = '/home/data/zhangzhiyuan/paviaCenter/pavia_gt.mat'
elif Target_name == "SA":
    class_num = 16
    IR_task, R_task = 10, 6
    test_data = '/home/data/zhangzhiyuan/Salinas/salinas_corrected.mat'
    test_label = '/home/data/zhangzhiyuan/Salinas/salinas_gt.mat'
elif Target_name == 'IP':
    class_num = 16
    IR_task, R_task = 10, 6
    test_data = '/home/data/zhangzhiyuan/IndianPines/16classes/indian_pines_corrected.mat'
    test_label = '/home/data/zhangzhiyuan/IndianPines/16classes/indian_pines_gt.mat'
elif Target_name == 'Ho':
    class_num = 15
    IR_task, R_task = 10, 5
    test_data = '/home/data/zhangzhiyuan/Houston13/Houston.mat'
    test_label = '/home/data/zhangzhiyuan/Houston13/Houston_gt.mat'

###############################################################################
parser = argparse.ArgumentParser(description="Few Shot Visual Recognition")
parser.add_argument("-f","--feature_dim", type=int, default=160)
parser.add_argument("-c","--src_input_dim", type=int, default=128)
parser.add_argument("-d","--tar_input_dim", type=int, default=103)  # PaviaU=103；salinas=204
parser.add_argument("-n","--n_dim",type = int, default=64)
parser.add_argument("-w","--class_num",type = int, default=class_num)  #UP class
parser.add_argument("-s","--shot_num_per_class", type=int, default = 1)
parser.add_argument("-b","--query_num_per_class", type=int, default = 19)
parser.add_argument("-e","--episode", type=int, default=20000)
parser.add_argument("-t","--test_episode", type=int, default=600)
parser.add_argument("-l","--learning_rate", type=float, default=0.0005)  #0.0005 0.001
# parser.add_argument("-g","--gpu",type=int, default=1)
parser.add_argument("-u","--hidden_unit", type=int, default=10)
# target
parser.add_argument("-m","--test_class_num", type=int, default=class_num)
parser.add_argument("-z","--test_lsample_num_per_class", type=int, default=5, help='5 4 3 2 1')

args = parser.parse_args(args=[])

# Hyper Parameters
Batch_size = 64
PATCHSIZE_half = 4
FEATURE_DIM = args.feature_dim
SRC_INPUT_DIMENSION = args.src_input_dim
TAR_INPUT_DIMENSION = args.tar_input_dim
N_DIMENSION = args.n_dim
CLASS_NUM = args.class_num
SHOT_NUM_PER_CLASS = args.shot_num_per_class
QUERY_NUM_PER_CLASS = args.query_num_per_class
EPISODE = args.episode
TEST_EPISODE = args.test_episode
LEARNING_RATE = args.learning_rate
# GPU = args.gpu
HIDDEN_UNIT = args.hidden_unit

TEST_CLASS_NUM = args.test_class_num  # the number of class
TEST_LSAMPLE_NUM_PER_CLASS = args.test_lsample_num_per_class  # the number of labeled samples per class 5 4 3 2 1

self_utils.same_seeds(0)
res_name = './result/' + Target_name + "_ZSDA_"

if not os.path.exists(log_path):
    os.makedirs(log_path)
writer = SummaryWriter(log_path)

# checkpoints_path = '1009_checkpoints_pre-train'
if not os.path.exists(checkpoints_path):
    os.makedirs(checkpoints_path)

classificationMap_path = 'result'
if not os.path.exists(classificationMap_path):
    os.makedirs(classificationMap_path)


# load source domain data set
with open(os.path.join('/home/data/zhangzhiyuan/Chikusei/', 'Chikusei_imdb_128.pickle'), 'rb') as handle:
    source_imdb = pickle.load(handle)
print(source_imdb.keys())
print(source_imdb['Labels'])

# process source domain data set
data_train = source_imdb['data']  # (77592, 9, 9, 128)
labels_train = source_imdb['Labels']  # 77592
# patchlab_train = source_imdb['patch_label']
print(data_train.shape)
print(labels_train.shape)
# print(patchlab_train.shape)
keys_all_train = sorted(list(set(labels_train)))  # class [0,...,18]
print(keys_all_train)  # [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]
label_encoder_train = {}  
for i in range(len(keys_all_train)):
    label_encoder_train[keys_all_train[i]] = i
print(label_encoder_train)

train_set = {}
for class_, path in zip(labels_train, data_train):
    if label_encoder_train[class_] not in train_set:
        train_set[label_encoder_train[class_]] = []
    train_set[label_encoder_train[class_]].append(path)
print(train_set.keys())
data = train_set
del train_set
del keys_all_train
del label_encoder_train

print("Num classes for source domain datasets: " + str(len(data)))
print(data.keys())
data = self_utils.sanity_check(data)  # 200 labels samples per class,class 18 only have 145 samples, which has been delete
print("Num classes of the number of class larger than 200: " + str(len(data)))

for class_ in data:
    for i in range(len(data[class_])):
        image_transpose = np.transpose(data[class_][i], (2, 0, 1))  # （9,9,128）-> (128,9,9)
        data[class_][i] = image_transpose

# source few-shot classification data
metatrain_data = data  # 18 classes, 200samples/class
print(len(metatrain_data.keys()), metatrain_data.keys())
del data

# source domain adaptation data
print(source_imdb['data'].shape)  # (77592, 9, 9, 128)
source_imdb['data'] = source_imdb['data'].transpose((1, 2, 3, 0))  #(9, 9, 100, 77592)
print(source_imdb['data'].shape)  #(9, 9, 100, 77592)
print(source_imdb['Labels'].shape)
source_dataset = self_utils.matcifar(source_imdb, train=1, d=3, medicinal=0)
source_loader = torch.utils.data.DataLoader(source_dataset, batch_size=Batch_size, shuffle=True, num_workers=0, drop_last=True)
del source_dataset, source_imdb
N_Train, N_Test_r, N_Test_ir = 0, 0, 0


Data_Band_Scaler, GroundTruth = self_utils.load_data2(test_data, test_label)
Taeget_alignment_set = {}
# get train_loader and test_loader
def get_train_test_loader(Data_Band_Scaler, GroundTruth, class_num, shot_num_per_class):
    print(Data_Band_Scaler.shape)  # (610, 340, 103)
    [nRow, nColumn, nBand] = Data_Band_Scaler.shape

    '''label start'''
    num_class = int(np.max(GroundTruth))
    data_band_scaler = self_utils.flip(Data_Band_Scaler)
    groundtruth = self_utils.flip(GroundTruth)
    del Data_Band_Scaler
    del GroundTruth

    HalfWidth = PATCHSIZE_half  # 4 patchsize
    G = groundtruth[nRow - HalfWidth:2 * nRow + HalfWidth, nColumn - HalfWidth:2 * nColumn + HalfWidth]
    data = data_band_scaler[nRow - HalfWidth:2 * nRow + HalfWidth, nColumn - HalfWidth:2 * nColumn + HalfWidth,:]

    [Row, Column] = np.nonzero(G)  # (10249,) (10249,)
    # print(Row)
    del data_band_scaler
    del groundtruth

    nSample = np.size(Row)
    print('number of sample', nSample)

    # Sampling samples
    train = {}
    test = {}
    test_r = {}
    test_ir = {}
    da_train = {}  # Data Augmentation
    m = int(np.max(G))  # 9
    nlabeled = TEST_LSAMPLE_NUM_PER_CLASS   # 5
    print('labeled number per class:', nlabeled)
    print((200 - nlabeled) / nlabeled + 1)
    print(math.ceil((200 - nlabeled) / nlabeled) + 1)  # 返回数字的上入整数。

    for i in range(m):
        indices = [j for j, x in enumerate(Row.ravel().tolist()) if G[Row[j], Column[j]] == i + 1]
        np.random.shuffle(indices)
        nb_val = shot_num_per_class

        # if i in IR_class_list:
        train[i] = indices[:nb_val]
        if i in IR_class_list:
            da_train[i] = []
            for j in range(math.ceil((200 - nlabeled) / nlabeled) + 1):
                da_train[i] += indices[:nb_val]
        # test[i] = indices[nb_val:]
        # append
        if i in R_class_list:
            test_r[i] = indices[nb_val:]
        else:
            test_ir[i] = indices[nb_val:]

    train_indices = []
    test_indices = []
    test_indices_r = []
    test_indices_ir = []
    da_train_indices = []
    for i in range(m):
        train_indices += train[i]
        if i in IR_class_list:
            da_train_indices += da_train[i]

        if i in R_class_list:
            test_indices_r += test_r[i]
        else:
            test_indices_ir += test_ir[i]

    np.random.shuffle(test_indices)
    np.random.shuffle(test_indices_r)
    np.random.shuffle(test_indices_ir)

    print('the number of train_indices:', len(train_indices))  # 520
    print('the number of test_indices:', len(test_indices))  # 9729
    print('the number of R task test_indices:', len(test_indices_r))  #
    print('the number of IR task test_indices:', len(test_indices_ir))  #
    print('the number of train_indices after data argumentation:', len(da_train_indices))  # 520
    print('labeled sample indices:', train_indices)


    nTrain = len(train_indices)
    nTest = len(test_indices)
    da_nTrain = len(da_train_indices)
    nTest_r = len(test_indices_r)
    nTest_ir = len(test_indices_ir)

    global N_Train
    global N_Test_r
    global N_Test_ir
    N_Train, N_Test_r, N_Test_ir = nTrain, nTest_r, nTest_ir

    # generate patch data
    imdb = {}
    imdb['data'] = np.zeros([2 * HalfWidth + 1, 2 * HalfWidth + 1, nBand, nTrain + nTest_r + nTest_ir], dtype=np.float32)  # (9,9,100,n)
    imdb['Labels'] = np.zeros([nTrain + nTest_r + nTest_ir], dtype=np.int64)
    imdb['set'] = np.zeros([nTrain + nTest_r + nTest_ir], dtype=np.int64)

    # aug_data
    aug_imdb = {}
    aug_imdb['data_0'] = np.zeros([2 * HalfWidth + 1, 2 * HalfWidth + 1, nBand, nTest_r], dtype=np.float32)
    aug_imdb['data_1'] = np.zeros([2 * HalfWidth + 1, 2 * HalfWidth + 1, nBand, nTest_r], dtype=np.float32)
    aug_imdb['data_2'] = np.zeros([2 * HalfWidth + 1, 2 * HalfWidth + 1, nBand, nTest_r], dtype=np.float32)
    aug_imdb['label'] = np.zeros([nTest_r], dtype=np.int64)

    RandPerm = train_indices + test_indices_ir + test_indices_r
    Row_loader = np.zeros([len(RandPerm), ], dtype=np.int32)
    Column_loader = np.zeros([len(RandPerm), ], dtype=np.int32)
    RandPerm = np.array(RandPerm)


    # for iSample in range(nTrain + nTest):
    for iSample in range(nTrain + nTest_r + nTest_ir):
        imdb['data'][:, :, :, iSample] = data[
                                         Row[RandPerm[iSample]] - HalfWidth:  Row[RandPerm[iSample]] + HalfWidth + 1,
                                         Column[RandPerm[iSample]] - HalfWidth: Column[
                                                                                    RandPerm[iSample]] + HalfWidth + 1,
                                         :]
        imdb['Labels'][iSample] = G[Row[RandPerm[iSample]], Column[RandPerm[iSample]]].astype(np.int64)
        Row_loader[iSample] = Row[RandPerm[iSample]]
        Column_loader[iSample] = Column[RandPerm[iSample]]

        if iSample >= nTrain + nTest_ir:
            # aug_imdb['data_1'][:, :, :, iSample - (nTrain + nTest_ir)] = utils.radiation_noise(imdb['data'][:, :, :, iSample])
            aug_imdb['data_1'][:, :, :, iSample - (nTrain + nTest_ir)] = imdb['data'][:, :, :, iSample]
            aug_imdb['data_0'][:, :, :, iSample - (nTrain + nTest_ir)] = imdb['data'][:, :, :, iSample]
            aug_imdb['data_2'][:, :, :, iSample - (nTrain + nTest_ir)] = imdb['data'][:, :, :, iSample]
            aug_imdb['label'][iSample - (nTrain + nTest_ir)] = imdb['Labels'][iSample]

    imdb['Labels'] = imdb['Labels'] - 1  # 1-16 --> 0-15
    imdb['set'] = np.hstack((np.ones([nTrain]), 2 * np.ones([nTest_ir]), 3 * np.ones([nTest_r]))).astype(np.int64)

    # aug
    #####
    aug_imdb['Row'] = Row_loader[(nTrain + nTest_ir):]
    aug_imdb['Clo'] = Column_loader[(nTrain + nTest_ir):]
    aug_imdb['label'] = aug_imdb['label'] - 1
    r_index = []
    for in_lab in range(len(R_class_list)):
        ind_i = np.where(aug_imdb['label'] == R_class_list[in_lab])[0]
        r_index.append(ind_i)
    for in_lab in range(len(R_class_list)):
        ind_i = r_index[in_lab]
        aug_imdb['label'][ind_i] = in_lab

    aug_imdb['data_0'] = aug_imdb['data_0'].transpose((3, 2, 0, 1))  # .copy()
    aug_imdb['data_1'] = aug_imdb['data_1'].transpose((3, 0, 1, 2)).copy()
    aug_imdb['data_2'] = aug_imdb['data_2'].transpose((3, 0, 1, 2)).copy()

    import pickle
    aug_name = checkpoints_path + '/aug_imdb_'+str(iDataSet)+'.pkl'
    if not os.path.exists(aug_name):
        from aug import Aug
        aug_imdb['data_1'] = Aug(aug_imdb['data_1']).transpose((0, 3, 1, 2)).copy()
        aug_imdb['data_2'] = Aug(aug_imdb['data_2']).transpose((0, 3, 1, 2)).copy()
        pickle.dump(aug_imdb, open(aug_name, 'wb'))
    else:
        aug_imdb = pickle.load(open(aug_name, "rb"))

    #####  get graph
    def neighbour(i_r, i_c, j_r, j_c):
        # if (i_r - 1 <= j_r) and (i_r + 1 >= j_r) and (i_c - 1 <= j_c) and (i_c + 1 >= j_c):
        if ((i_r - 1 == j_r) or (i_r + 1 == j_r)) and ((i_c - 1 == j_c) or (i_c + 1 == j_c)):
            return True
        else:
            return False

    num_nodes = aug_imdb['Row'].shape[0]
    from collections import defaultdict
    adj_lists = defaultdict(set)

    adj_name = checkpoints_path + '/adj_' + str(iDataSet) + '.pkl'
    if not os.path.exists(adj_name):
        start_time = time.time()
        for nod_i in range(num_nodes):
            nod_r, nod_c = aug_imdb['Row'][nod_i], aug_imdb['Clo'][nod_i]
            rows = aug_imdb['Row'][nod_i + 1:]
            clos = aug_imdb['Clo'][nod_i + 1:]

            row_index = np.where((rows <= (nod_r + 1)) & (rows >= (nod_r - 1)))[0]
            clo_index = np.where((clos <= (nod_c + 1)) & (clos >= (nod_c - 1)))[0]
            inter = np.intersect1d(row_index, clo_index)
            # print(inter)

            for nod_j in range(len(inter)):
                loc_j = (nod_i + inter[nod_j] + 1)
                j_row, j_clo = aug_imdb['Row'][loc_j], aug_imdb['Clo'][loc_j]

                if neighbour(nod_r, nod_c, j_row, j_clo):
                    adj_lists[nod_i].add(loc_j)

        pickle.dump(adj_lists, open(adj_name, 'wb'))

        adj_time = time.time()
        print('adj time: ', adj_time - start_time)
    else:
        adj_lists = pickle.load(open(adj_name, "rb"))
    print('adj_lists', adj_lists)

    ###########

    Taeget_alignment_set['data'] = imdb['data'][:, :, :, 0:N_Train].transpose((3, 2, 0, 1))
    Taeget_alignment_set['label'] = imdb['Labels'][0:N_Train]

    print('Data is OK.')

    #####################################
    # del train_dataset
    r_t_ft_dataset = self_utils.fintuning_matcifar(aug_imdb['data_0'], aug_imdb['label'], aug_imdb['Row'],
                                                   aug_imdb['Clo'])
    r_t_ft_loader = torch.utils.data.DataLoader(r_t_ft_dataset, batch_size=128, shuffle=False, num_workers=0)
    r_t_ft_aug1_dataset = self_utils.fintuning_matcifar_1(aug_imdb['data_1'], aug_imdb['label'])
    r_t_aug1_loader = torch.utils.data.DataLoader(r_t_ft_aug1_dataset, batch_size=128, shuffle=False, num_workers=0)
    r_t_ft_aug2_dataset = self_utils.fintuning_matcifar_2(aug_imdb['data_2'], aug_imdb['label'])
    r_t_aug2_loader = torch.utils.data.DataLoader(r_t_ft_aug2_dataset, batch_size=128, shuffle=False, num_workers=0)

    del r_t_ft_dataset, r_t_ft_aug1_dataset, r_t_ft_aug2_dataset

    r_t_test_dataset = self_utils.matcifar_position(imdb, Row_loader[nTrain + nTest_ir:],
                                                    Column_loader[nTrain + nTest_ir:], train=2, d=3, medicinal=0)
    r_t_loader = torch.utils.data.DataLoader(r_t_test_dataset, batch_size=512, shuffle=False, num_workers=0)
    r_t_test_loader = torch.utils.data.DataLoader(r_t_test_dataset, batch_size=128, shuffle=False, num_workers=0)

    ir_t_test_dataset = self_utils.matcifar(imdb, train=3, d=3, medicinal=0)
    ir_t_loader = torch.utils.data.DataLoader(ir_t_test_dataset, batch_size=512, shuffle=False, num_workers=0)
    ir_t_test_loader = torch.utils.data.DataLoader(ir_t_test_dataset, batch_size=128, shuffle=False, num_workers=0)

    del r_t_test_dataset, ir_t_test_dataset
    del imdb


    # Data Augmentation for target domain for training
    imdb_da_train = {}
    imdb_da_train['data'] = np.zeros([2 * HalfWidth + 1, 2 * HalfWidth + 1, nBand, da_nTrain],  dtype=np.float32)  # (9,9,100,n)
    imdb_da_train['Labels'] = np.zeros([da_nTrain], dtype=np.int64)
    imdb_da_train['set'] = np.zeros([da_nTrain], dtype=np.int64)

    da_RandPerm = np.array(da_train_indices)
    for iSample in range(da_nTrain):  # radiation_noise，flip_augmentation
        imdb_da_train['data'][:, :, :, iSample] = self_utils.radiation_noise(
            data[Row[da_RandPerm[iSample]] - HalfWidth:  Row[da_RandPerm[iSample]] + HalfWidth + 1,
            Column[da_RandPerm[iSample]] - HalfWidth: Column[da_RandPerm[iSample]] + HalfWidth + 1, :])
        imdb_da_train['Labels'][iSample] = G[Row[da_RandPerm[iSample]], Column[da_RandPerm[iSample]]].astype(np.int64)

    imdb_da_train['Labels'] = imdb_da_train['Labels'] - 1  # 1-16 0-15
    imdb_da_train['set'] = np.ones([da_nTrain]).astype(np.int64)
    print('ok')

    #################################################################################################
    print(imdb_da_train.keys())
    print(imdb_da_train['data'].shape)  # (9, 9, 100, 225)
    print(imdb_da_train['Labels'])


    # target data with data augmentation
    target_da_datas = np.transpose(imdb_da_train['data'], (3, 2, 0, 1))  # (9,9,100, 1800)->(1800, 100, 9, 9)
    print(target_da_datas.shape)
    target_da_labels = imdb_da_train['Labels']  # (1800,)
    print('target data augmentation label:', target_da_labels)

    target_da_train_set = {}
    clas = IR_class_list
    for class_, path in zip(target_da_labels, target_da_datas):
        # if class_ not in target_da_train_set:  # append dic
        if class_ not in target_da_train_set and class_ in clas:
            target_da_train_set[class_] = []
        if class_ in clas:
            target_da_train_set[class_].append(path)

    target_da_metatrain_data = target_da_train_set
    print(target_da_metatrain_data.keys())

    target_da_train_set2 = {}
    clas = R_class_list
    for class_, path in zip(target_da_labels, target_da_datas):
        # if class_ not in target_da_train_set:  # append dic
        if class_ not in target_da_train_set2 and class_ in clas:
            target_da_train_set2[class_] = []
        if class_ in clas:
            target_da_train_set2[class_].append(path)
    target_da_metatrain_data2 = target_da_train_set2

    # target domain : batch samples for domian adaptation
    print(imdb_da_train['data'].shape)  # (9, 9, 100, 225)
    print(imdb_da_train['Labels'])
    target_dataset = self_utils.matcifar(imdb_da_train, train=1, d=3, medicinal=0)
    target_loader = torch.utils.data.DataLoader(target_dataset, batch_size=Batch_size, shuffle=True, num_workers=0,
                                                drop_last=True)
    del target_dataset


    # return train_loader, r_t_test_loader, ir_t_test_loader, imdb_da_train, G, RandPerm, Row, Column, nTrain
    # return r_t_test_loader, ir_t_test_loader, imdb_da_train, G, RandPerm, Row, Column, nTrain
    return r_t_test_loader, r_t_loader, ir_t_test_loader, ir_t_loader, imdb_da_train, G, RandPerm, Row, Column, \
           r_t_ft_loader, r_t_aug1_loader, r_t_aug2_loader, aug_imdb, adj_lists, target_da_metatrain_data, target_da_metatrain_data2, target_loader


crossEntropy = nn.CrossEntropyLoss().cuda()
domain_criterion = nn.BCEWithLogitsLoss().cuda()


# run 10 times
nDataSet = 4
EPISODE = 10000  # 10000
EPISODE_stage2 = 1

MSE_max = 100000
# all data
acc = np.zeros([nDataSet, 1])
A = np.zeros([nDataSet, CLASS_NUM])
k = np.zeros([nDataSet, 1])

# R_task data
acc_r = np.zeros([nDataSet, 1])
A_r = np.zeros([nDataSet, R_task])
k_r = np.zeros([nDataSet, 1])

# IR_task data
acc_ir = np.zeros([nDataSet, 1])
A_ir = np.zeros([nDataSet, IR_task])
k_ir = np.zeros([nDataSet, 1])

best_predict_r, best_predict_ir, best_predict_all = [], [], []
best_R_predict, best_IR_predict, best_all_pred = [], [], []
best_episdoe_record = [i for i in range(10)]
best_acc_all = 0.0
best_G, best_RandPerm, best_Row, best_Column, best_nTrain = None, None, None, None, None

# seeds = [1330, 1220, 1336, 1337, 1224, 1236, 1226, 1235, 1233, 1229]
# seeds_class = [12, 13, 14, 15, 16, 17, 18, 19, 20, 21]  # 2 3
seeds = [1324, 1223, 1226, 1235, 1233, 1229, 12, 1330, 1320, 1320]  # 2 3
# seeds = [123, 152, 166, 172, 284, 365, 377, 101, 256, 258]
# seeds = [2345, 2346, 2347, 2348, 2349]  # 2346
######
X = []
Y_inter = []
Y_intra = []
Y_cls = []

losses_record = np.zeros([EPISODE, 4])
loss_x = np.transpose(np.arange(0, EPISODE))

import scipy.sparse as sp
def normalize(mx):  # 归一化
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(mx)
    return mx

# train
for iDataSet in range(nDataSet):
    # load target domain data for training and testing
    class_list = np.arange(0, class_num).tolist()
    if Select_Method == 'Seq':
        IR_class_list = class_list[0:IR_task]
        R_class_list = class_list[IR_task:]
        print("IR_task classes: ", IR_class_list)
        print("R_task classes: ", R_class_list)
    else:
        # random.seed(12)
        # random.seed(seeds_class[iDataSet])
        random.seed(seeds[iDataSet])
        IR_class_list = random.sample(class_list, IR_task)  # list
        print("IR_task classes: ", IR_class_list)
        R_class_list = list(set(class_list) - set(IR_class_list))
        print("R_task classes: ", R_class_list)

    np.random.seed(seeds[iDataSet])
    # np.random.seed(1320)

    r_t_test_loader, r_t_loader, ir_t_test_loader, ir_t_loader, imdb_da_train, G, RandPerm, Row, Column, r_t_ft_loader, \
    r_t_aug1_loader, r_t_aug2_loader, aug_imdb, adj_lists, target_da_metatrain_data, target_da_metatrain_data2, target_loader = get_train_test_loader(
        Data_Band_Scaler=Data_Band_Scaler, GroundTruth=GroundTruth, class_num=class_num,
        shot_num_per_class=TEST_LSAMPLE_NUM_PER_CLASS)

    cfg = Target_name
    T_r_data, T_r_labels = Taeget_alignment_set['data'], Taeget_alignment_set['label']


    last_accuracy = 0.0
    best_episdoe = 0
    train_loss = []
    test_acc = []
    S2T_list = []

    running_D_loss, running_F_loss = 0.0, 0.0
    running_label_loss = 0
    running_domain_loss = 0
    total_hit, total_num = 0.0, 0.0
    test_acc_list = []

    best_R_data, best_R_lab = None, None

    source_iter = iter(source_loader)
    target_iter = iter(target_loader)
    len_dataloader = min(len(source_loader), len(target_loader))
    train_start = time.time()

    # # stage 1
    # model = ZSDAModel(cfg, IR_task, R_task, IR_list=IR_class_list, R_list=R_class_list, T_r_data=T_r_data,
    #                   T_r_labels=T_r_labels, adj_lists=adj_lists,
    #                   path=checkpoints_path)
    # print("Training...")
    # for episode in range(EPISODE):  # EPISODE = 90000
    #     # get domain adaptation data from  source domain and target domain
    #     try:
    #         source_data, source_label = source_iter.next()
    #     except Exception as err:
    #         source_iter = iter(source_loader)
    #         source_data, source_label = source_iter.next()
    #
    #     try:
    #         target_data, target_label = target_iter.next()
    #     except Exception as err:
    #         target_iter = iter(target_loader)
    #         target_data, target_label = target_iter.next()
    #
    #     # source domain zero-shot + domain adaptation
    #     # get zero-shot classification samples
    #     S_ir_task = self_utils.Task(metatrain_data, CLASS_NUM, IR_task, 0, 20, 1, IR_class_list=IR_class_list)  # 5， 1，15
    #     S_ir_dataloader = self_utils.get_HBKC_data_loader(S_ir_task, num_per_class=20, split="all", shuffle=True)
    #
    #     S_r_task = self_utils.Task(metatrain_data, CLASS_NUM, IR_task, 0, 20, 2, R_class_list=R_class_list)  # 5， 1，15
    #     S_r_dataloader = self_utils.get_HBKC_data_loader(S_r_task, num_per_class=20, split="all", shuffle=True)
    #
    #     T_ir_task = self_utils.Task(target_da_metatrain_data, CLASS_NUM, IR_task, 0, 20, 3, IR_class_list=IR_class_list)
    #     T_ir_dataloader = self_utils.get_HBKC_data_loader(T_ir_task, num_per_class=20, split="all", shuffle=True)
    #
    #     S_ir_data, S_ir_labels = S_ir_dataloader.__iter__().next()  # (5, 100, 9, 9)
    #     S_r_data, S_r_labels = S_r_dataloader.__iter__().next()
    #
    #     T_ir_data, T_ir_labels = T_ir_dataloader.__iter__().next()  # (5, 100, 9, 9)
    #     # T_r_data, T_r_labels = T_r_dataloader.__iter__().next()
    #
    #     best_R_data, best_R_lab = S_r_data.numpy(), S_r_labels.numpy()
    #
    #     model.set_hyper_input(irt_s=S_ir_data, irt_s_lab=S_ir_labels, irt_t=T_ir_data, irt_t_lab=T_ir_labels,
    #                           rt_s=S_r_data, rt_s_lab=S_r_labels)
    #     losses = model.update()
    #     # model.update()
    #     losses_record[episode, 0] = losses[0].cpu().detach().numpy()
    #     losses_record[episode, 1] = losses[1].cpu().detach().numpy()
    #     losses_record[episode, 2] = losses[2].cpu().detach().numpy()
    #     losses_record[episode, 3] = losses[3].cpu().detach().numpy()
    #
    #     # print('episode {:>3d}:  loss1: {:6.4f}, '
    #     #       'loss2: {:6.4f}, loss3: {:6.4f}, loss4: {:6.4f}'.format(
    #     #     episode + 1, losses[0].item(),
    #     #     losses[1].item(), losses[2].item(), losses[3].item()))
    #
    #     # #test
    #     #
    #     if (episode + 1) % 100 == 0 or episode == 0:
    #         # test
    #         print("Testing ...")
    #         train_end = time.time()
    #         # network.eval()
    #         total_rewards = 0
    #         counter = 0
    #         accuracies = []
    #         predict = np.array([], dtype=np.int64)
    #         labels = np.array([], dtype=np.int64)
    #
    #         R_accuracy, R_di_accuracy, IR_accuracy, IR_di_accuracy, \
    #         R_predict, R_labels, IR_predict, IR_labels, s2t_list = model.test(r_t_test_loader, 'rt', ir_t_test_loader, 'irt',
    #                                                                           rt_s_data=S_r_data, rt_s_lab=S_r_labels, )
    #         print('Testing:  R_accuracy : {:6.4f}, R_di_accuracy : {:6.4f}, IR_accuracy : {:6.4f}, IR_di_accuracy : {:6.4f}'.format(
    #             R_accuracy, R_di_accuracy, IR_accuracy, IR_di_accuracy))
    #
    #         all_label = np.concatenate((IR_labels, R_labels), axis=0)
    #         all_pred = np.concatenate((IR_predict, R_predict), axis=0)
    #         all_acc = np.sum(all_label == all_pred) / all_pred.shape[0]
    #         if IR_accuracy > last_accuracy:  # or R_di_accuracy > last_accuracy:
    #         # if R_di_accuracy > last_accuracy:  # or R_di_accuracy > last_accuracy:
    #             # save networks
    #             model.save_networks(epoch=episode, iter=iDataSet)
    #             print("save networks for episode:", episode)
    #             sio.savemat(checkpoints_path+'/best_'+str(iDataSet)+'.mat', {'data': best_R_data, 'label': best_R_lab})
    #             print("save data for episode:", episode)
    #
    #             last_accuracy = IR_accuracy
    #             S2T_list = s2t_list
    #
    #             best_episdoe = episode
    #             acc_r[iDataSet] = R_accuracy
    #             C_r = metrics.confusion_matrix(R_labels, R_predict)
    #             A_r[iDataSet, :] = np.diag(C_r) / np.sum(C_r, 1, dtype=np.float)
    #             k_r[iDataSet] = metrics.cohen_kappa_score(R_labels, R_predict)
    #
    #             acc_ir[iDataSet] = IR_accuracy
    #             C_ir = metrics.confusion_matrix(IR_labels, IR_predict)
    #             A_ir[iDataSet, :] = np.diag(C_ir) / np.sum(C_ir, 1, dtype=np.float)
    #             k_ir[iDataSet] = metrics.cohen_kappa_score(IR_labels, IR_predict)
    #
    #             # all data
    #             all_label = np.concatenate((IR_labels, R_labels), axis=0)
    #             all_pred = np.concatenate((IR_predict, R_predict), axis=0)
    #
    #             acc[iDataSet] = np.sum(all_label == all_pred) / all_pred.shape[0]
    #             C = metrics.confusion_matrix(all_label, all_pred)
    #             A[iDataSet, :] = np.diag(C) / np.sum(C, 1, dtype=np.float)
    #             k[iDataSet] = metrics.cohen_kappa_score(all_label, all_pred)
    #
    #             best_R_predict, best_IR_predict, best_all_pred = R_predict, IR_predict, all_pred
    #             best_episdoe_record[iDataSet] = best_episdoe + 1
    #         print('best episode:[{}], best R_accuracy={}, best R_di_accuracy={}'.format(best_episdoe + 1, last_accuracy, R_di_accuracy))
    #         print('best episode:[{}], best IR_accuracy={}, best IR_di_accuracy={}, all_accuracy={}'.format(best_episdoe + 1, IR_accuracy,
    #                                                                                     IR_di_accuracy, acc[iDataSet]))
    #
    # del model

    # stage 2
    model = ZSDAModel(cfg, IR_task, R_task, IR_list=IR_class_list, R_list=R_class_list, T_r_data=T_r_data,
                      T_r_labels=T_r_labels, adj_lists=adj_lists, path=checkpoints_path)
    model.load_networks(iter=iDataSet, path=checkpoints_path)#+'_clas/')
    loaddata = sio.loadmat(checkpoints_path+'/best_'+str(iDataSet)+'.mat')
    S_r_data, S_r_labels = torch.Tensor(loaddata['data']), torch.Tensor(loaddata['label']).squeeze()

    print("Testing ...")
    predict = np.array([], dtype=np.int64)
    labels = np.array([], dtype=np.int64)
    R_accuracy, R_di_accuracy, IR_accuracy, IR_di_accuracy, \
    R_predict, R_labels, IR_predict, IR_labels, S2T_list = model.test(r_t_loader, 'rt', ir_t_loader, 'irt',
                                                            rt_s_data=S_r_data, rt_s_lab=S_r_labels,
                                                            SELF_s2t=None)
    print(
        'Pre Testing:  R_accuracy : {:6.4f}, R_di_accuracy : {:6.4f}, IR_accuracy : {:6.4f}, IR_di_accuracy : {:6.4f}'.format(
            R_accuracy, R_di_accuracy, IR_accuracy, IR_di_accuracy))

    best_acc_r_t = R_accuracy
    acc_r[iDataSet] = R_accuracy
    C_r = metrics.confusion_matrix(R_labels, R_predict)
    A_r[iDataSet, :] = np.diag(C_r) / np.sum(C_r, 1, dtype=np.float)
    k_r[iDataSet] = metrics.cohen_kappa_score(R_labels, R_predict)

    acc_ir[iDataSet] = IR_accuracy
    C_ir = metrics.confusion_matrix(IR_labels, IR_predict)
    A_ir[iDataSet, :] = np.diag(C_ir) / np.sum(C_ir, 1, dtype=np.float)
    k_ir[iDataSet] = metrics.cohen_kappa_score(IR_labels, IR_predict)

    # all data
    all_label = np.concatenate((IR_labels, R_labels), axis=0)
    all_pred = np.concatenate((IR_predict, R_predict), axis=0)

    acc[iDataSet] = np.sum(all_label == all_pred) / all_pred.shape[0]
    C = metrics.confusion_matrix(all_label, all_pred)
    A[iDataSet, :] = np.diag(C) / np.sum(C, 1, dtype=np.float)
    k[iDataSet] = metrics.cohen_kappa_score(all_label, all_pred)
    # all_label, all_pred, C = None, None, None
    # acc[iDataSet] = 0

    best_R_predict, best_IR_predict = R_predict, IR_predict
    print('Pre testing best R_accuracy={}, best R_di_accuracy={}'.format(best_acc_r_t, R_di_accuracy))
    print('Pre testing best IR_accuracy={}, best IR_di_accuracy={}, all_accuracy={}'.format(IR_accuracy,
                                                                                            IR_di_accuracy,
                                                                                            acc[iDataSet] * 100))
    ####################################################
    batchsize = 128
    ITER = math.ceil(r_t_ft_loader.dataset.data_len / batchsize)
    # print('ITERATION: ', ITER)
    print("Fine-tuning...")

    # last_accuracy = 0.0
    # best_episdoe = 0
    # train_loss = []
    # test_acc = []
    #
    # running_D_loss, running_F_loss = 0.0, 0.0
    # running_label_loss = 0
    # running_domain_loss = 0
    # total_hit, total_num = 0.0, 0.0
    # test_acc_list = []

    # ft_iter = iter(r_t_ft_loader)
    # aug1_iter = iter(r_t_aug1_loader)
    # aug2_iter = iter(r_t_aug2_loader)
    # fi_fea, aug1_fea, aug2_fea, R_predict = model.getRTfeas(ft_iter, aug1_iter, aug2_iter, SELF_s2t=S2T_list)
    fi_fea, aug1_fea, aug2_fea, R_predict = model.getRTfeas(r_t_ft_loader, r_t_aug1_loader, r_t_aug2_loader, SELF_s2t=S2T_list, ITER=ITER)
    fi_fea = normalize(fi_fea)
    aug1_fea = normalize(aug1_fea)
    aug2_fea = normalize(aug2_fea)

    graph_data = {}
    graph_data['fea'] = fi_fea
    graph_data['fea_aug1'] = aug1_fea
    graph_data['fea_aug2'] = aug2_fea
    graph_data['no_lab'] = R_predict
    graph_data['gt'] = aug_imdb['label']
    graph_data['row'] = aug_imdb['Row']
    graph_data['clo'] = aug_imdb['Clo']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    fi_fea = torch.tensor(fi_fea).to(device)
    aug1_fea = torch.tensor(aug1_fea).to(device)
    aug2_fea = torch.tensor(aug2_fea).to(device)
    model.graph_init(fi_fea, aug1_fea, aug2_fea, depth=1)
    R_acc, R_AA_r, R_AA, fin_lab, epoch, iteration = model.finetune(graph_data, Iter=iDataSet, Epoch=20, randomstate=seeds[iDataSet])  # seeds[0])  234

    # compute
    acc_r[iDataSet] = R_acc
    C_r = metrics.confusion_matrix(R_labels, fin_lab)
    best_C_r = C_r
    A_r[iDataSet, :] = np.diag(C_r) / np.sum(C_r, 1, dtype=np.float)
    k_r[iDataSet] = metrics.cohen_kappa_score(R_labels, fin_lab)

    # all data
    # all_label = np.concatenate((IR_labels, R_labels), axis=0)
    all_pred = np.concatenate((IR_predict, fin_lab), axis=0)
    all_label = np.array(all_label, dtype=np.int32)
    all_pred = np.array(all_pred, dtype=np.int32)
    acc[iDataSet] = np.sum(all_label == all_pred) / all_pred.shape[0]
    C = metrics.confusion_matrix(all_label, all_pred)
    A[iDataSet, :] = np.diag(C) / np.sum(C, 1, dtype=np.float)
    k[iDataSet] = metrics.cohen_kappa_score(all_label, all_pred)

    best_predict_r, best_IR_predict, best_predict_all = fin_lab, IR_predict, all_pred
    best_G, best_RandPerm, best_Row, best_Column = G, RandPerm, Row, Column
    best_epoch, best_iter = epoch, iteration
    print('epoch: {:>3d} best iteration:[{}], best accuracy={}'.format(best_epoch, best_iter, acc[iDataSet]))
    print('***********************************************************************************')

# # ac
AA_r = np.mean(A_r, 1)
AAMean_r = np.mean(AA_r, 0)
AAStd_r = np.std(AA_r)
AMean_r = np.mean(A_r, 0)
AStd_r = np.std(A_r, 0)
OAMean_r = np.mean(acc_r)
OAStd_r = np.std(acc_r)
kMean_r = np.mean(k_r)
kStd_r = np.std(k_r)
# print ("train time per DataSet(s): " + "{:.5f}".format(train_end-train_start))
# print("test time per DataSet(s): " + "{:.5f}".format(test_end-train_end))
print("R_task average OA: " + "{:.2f}".format(OAMean_r) + " +- " + "{:.2f}".format(OAStd_r))
print("R_task average AA: " + "{:.2f}".format(100 * AAMean_r) + " +- " + "{:.2f}".format(100 * AAStd_r))
print("R_task average kappa: " + "{:.4f}".format(100 * kMean_r) + " +- " + "{:.4f}".format(100 * kStd_r))
print("R_task accuracy for each class: ")
# for i in range(R_task):
#     print("Class " + str(R_class_list[i]) + ": " + "{:.2f}".format(100 * AMean_r[i]) + " +- " + "{:.2f}".format(100 * AStd_r[i]))
print('********************************************************')
# # ac
AA_ir = np.mean(A_ir, 1)
AAMean_ir = np.mean(AA_ir, 0)
AAStd_ir = np.std(AA_ir)
AMean_ir = np.mean(A_ir, 0)
AStd_ir = np.std(A_ir, 0)
OAMean_ir = np.mean(acc_ir)
OAStd_ir = np.std(acc_ir)
kMean_ir = np.mean(k_ir)
kStd_ir = np.std(k_ir)
# print ("train time per DataSet(s): " + "{:.5f}".format(train_end-train_start))
# print("test time per DataSet(s): " + "{:.5f}".format(test_end-train_end))
print("IR_task average OA: " + "{:.2f}".format(OAMean_ir) + " +- " + "{:.2f}".format(OAStd_ir))
print("IR_task average AA: " + "{:.2f}".format(100 * AAMean_ir) + " +- " + "{:.2f}".format(100 * AAStd_ir))
print("IR_task average kappa: " + "{:.4f}".format(100 * kMean_ir) + " +- " + "{:.4f}".format(100 * kStd_ir))
print("IR_task accuracy for each class: ")
# for i in range(IR_task):
#     print("Class " + str(IR_class_list[i]) + ": " + "{:.2f}".format(100 * AMean_ir[i]) + " +- " + "{:.2f}".format(100 * AStd_ir[i]))
print('********************************************************')
# # ac
AA = np.mean(A, 1)
AAMean = np.mean(AA, 0)
AAStd = np.std(AA)
AMean = np.mean(A, 0)
AStd = np.std(A, 0)
OAMean = np.mean(acc)
OAStd = np.std(acc)
kMean = np.mean(k)
kStd = np.std(k)
# print ("train time per DataSet(s): " + "{:.5f}".format(train_end-train_start))
# print("test time per DataSet(s): " + "{:.5f}".format(test_end-train_end))
print ("average OA: " + "{:.2f}".format(100 * OAMean) + " +- " + "{:.2f}".format(100 * OAStd))
print ("average AA: " + "{:.2f}".format(100 * AAMean) + " +- " + "{:.2f}".format(100 * AAStd))
print ("average kappa: " + "{:.4f}".format(100 * kMean) + " +- " + "{:.4f}".format(100 * kStd))
print ("accuracy for each class: ")
for i in range(CLASS_NUM):
    print("Class " + str(i) + ": " + "{:.2f}".format(100 * AMean[i]) + " +- " + "{:.2f}".format(100 * AStd[i]))

best_iDataset = 0
for i in range(len(acc)):
    print('{}:{}'.format(i, 100 * acc[i]))
    if acc[i] > acc[best_iDataset]:
        best_iDataset = i
print('best acc all={}'.format(100 * acc[best_iDataset]))
print('best episode record: {}'.format(best_episdoe_record))

#################classification map################################
def save_png(save_G=None, task='R', add_name='_'):
    if task == 'R':
        path_final = res_name + add_name + 'R.png'
    elif task == 'IR':
        path_final = res_name + add_name + 'IR.png'
    elif task == 'all':
        path_final = res_name + add_name + 'all.png'
    elif task == 'GT':
        path_final = res_name + add_name + 'GT.png'
    hsi_pic = np.zeros((save_G.shape[0], save_G.shape[1], 3))
    for i in range(save_G.shape[0]):
        for j in range(save_G.shape[1]):
            if save_G[i][j] == 0:
                hsi_pic[i, j, :] = [0, 0, 0]
            if save_G[i][j] == 1:
                hsi_pic[i, j, :] = [230, 25, 75]
            if save_G[i][j] == 2:
                hsi_pic[i, j, :] = [60, 180, 75]
            if save_G[i][j] == 3:
                hsi_pic[i, j, :] = [255, 255, 25]
            if save_G[i][j] == 4:
                hsi_pic[i, j, :] = [67, 99, 216]
            if save_G[i][j] == 5:
                hsi_pic[i, j, :] = [245, 130, 49]
            if save_G[i][j] == 6:
                hsi_pic[i, j, :] = [145, 30, 180]
            if save_G[i][j] == 7:
                hsi_pic[i, j, :] = [66, 212, 244]
            if save_G[i][j] == 8:
                hsi_pic[i, j, :] = [240, 50, 230]
            if save_G[i][j] == 9:
                hsi_pic[i, j, :] = [191, 239, 69]
            if save_G[i][j] == 10:
                hsi_pic[i, j, :] = [250, 190, 212]
            if save_G[i][j] == 11:
                hsi_pic[i, j, :] = [70, 153, 144]
            if save_G[i][j] == 12:
                hsi_pic[i, j, :] = [220, 190, 255]
            if save_G[i][j] == 13:
                hsi_pic[i, j, :] = [154, 99, 36]
            if save_G[i][j] == 14:
                hsi_pic[i, j, :] = [255, 250, 200]
            if save_G[i][j] == 15:
                hsi_pic[i, j, :] = [128, 0, 0]
            if save_G[i][j] == 16:
                hsi_pic[i, j, :] = [170, 255, 195]
            if save_G[i][j] == 17:
                hsi_pic[i, j, :] = [128, 128, 0]
            if save_G[i][j] == 18:
                hsi_pic[i, j, :] = [255, 255, 255]

    hsi_pic = hsi_pic.astype(np.uint8)
    hsi_pic = cv2.cvtColor(hsi_pic, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path_final, hsi_pic)

# save_png(best_G, 'GT')
# R_G, IR_G = best_G, best_G
R_G, IR_G = np.zeros_like(best_G), np.zeros_like(best_G)
# IR task class map
# for i in R_class_list:
#     IR_G[IR_G == i+1] = 0
for i in range(len(best_predict_ir)):  #
    IR_G[best_Row[best_RandPerm[N_Train + i]]][best_Column[best_RandPerm[N_Train + i]]] = best_predict_ir[i] + 1
    best_G[best_Row[best_RandPerm[N_Train + i]]][best_Column[best_RandPerm[N_Train + i]]] = best_predict_ir[i] + 1
save_png(IR_G, task='IR')

# R task class map
# for i in IR_class_list:
#     R_G[R_G == i+1] = 0
for i in range(len(best_predict_r)):  #
    R_G[best_Row[best_RandPerm[N_Train + N_Test_ir + i]]][best_Column[best_RandPerm[N_Train + N_Test_ir + i]]] = best_predict_r[i] + 1
    best_G[best_Row[best_RandPerm[N_Train + N_Test_ir + i]]][best_Column[best_RandPerm[N_Train + N_Test_ir + i]]] = best_predict_r[i] + 1
save_png(R_G, task='R')
save_png(best_G, task='all')
#
# for i in range(len(best_predict_all)):  # predict ndarray <class 'tuple'>: (9729,)
#     best_G[best_Row[best_RandPerm[N_Train + i]]][best_Column[best_RandPerm[N_Train + i]]] = best_predict_all[i] + 1

