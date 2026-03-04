#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6

import copy

import numpy as np
import torch
from torchvision import datasets, transforms
from sampling import mnist_iid, mnist_noniid, mnist_noniid_unequal, generic_noniid
from sampling import cifar_iid, cifar_noniid


def get_dataset(args):
    """ Returns train and test datasets and a user group which is a dict where
    the keys are the user index and the values are the corresponding data for
    each of those users.
    """

    if args.dataset == 'cifar':
        data_dir = '../data/cifar/'
        apply_transform = transforms.Compose(
            [transforms.ToTensor(),
             transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

        train_dataset = datasets.CIFAR10(data_dir, train=True, download=True,
                                       transform=apply_transform)

        test_dataset = datasets.CIFAR10(data_dir, train=False, download=True,
                                      transform=apply_transform)

        # sample training data amongst users
        if args.iid:
            # Sample IID user data from Mnist
            user_groups = cifar_iid(train_dataset, args.num_users)
        else:
            # Sample Non-IID user data from Mnist
            if args.unequal:
                # Chose uneuqal splits for every user
                raise NotImplementedError()
            else:
                # Chose euqal splits for every user
                user_groups = cifar_noniid(train_dataset, args.num_users)

    elif args.dataset == 'mnist' or args.dataset == 'fmnist':
        print("11111111111111111111111111111111111")
        if args.dataset == 'mnist':
            data_dir = '../data/mnist/'
            apply_transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))])
            train_dataset = datasets.MNIST(data_dir, train=True, download=True,
                                           transform=apply_transform)
            test_dataset = datasets.MNIST(data_dir, train=False, download=True,
                                          transform=apply_transform)
        else:
            data_dir = '../data/fmnist/'
            apply_transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.2860,), (0.3530,))])
            train_dataset = datasets.FashionMNIST(data_dir, train=True, download=True,
                                                   transform=apply_transform)
            test_dataset = datasets.FashionMNIST(data_dir, train=False, download=True,
                                                  transform=apply_transform)

        # sample training data amongst users
        if args.iid:
            # Sample IID user data from Mnist
            user_groups = mnist_iid(train_dataset, args.num_users)
        else:
            # Sample Non-IID user data from Mnist
            if args.unequal:
                # Chose uneuqal splits for every user
                user_groups = mnist_noniid_unequal(train_dataset, args.num_users)
            else:
                # Chose euqal splits for every user
                user_groups = mnist_noniid(train_dataset, args.num_users)

    elif args.dataset == 'medmnist':

        from data.medmnist import MedMNISTDataset  # 确保路径正确
        print("[DEBUG] Using MedMNISTDataset from medmnist.py")
        train_dataset = MedMNISTDataset(split='train')
        test_dataset = MedMNISTDataset(split='test')

        # Sample training data amongst users
        if args.iid:
            user_groups = mnist_iid(train_dataset, args.num_users)
        else:
            # 可以后续自定义 non-iid 划分，这里暂时复用 mnist 的方法
            if args.unequal:
                raise NotImplementedError("Non-IID unequal split not implemented for medmnist.")
            else:
                user_groups = generic_noniid(train_dataset, args.num_users)

    # elif args.dataset == 'medmnist':
    #
    #     from data.medmnist import MedMNISTDataset  # 确保路径正确
    #     print("[DEBUG] Using MedMNISTDataset from medmnist.py")
    #     train_dataset = MedMNISTDataset(split='train')
    #     test_dataset = MedMNISTDataset(split='test')
    #
    #     # Sample training data amongst users
    #     if args.iid:
    #         user_groups = medmnist_variable_split(train_dataset, args.num_users)
    #     else:
    #         raise NotImplementedError("MedMNIST 非 IID 暂未实现")

    elif args.dataset == 'har':

        from data.har import HARDataset
        print("[DEBUG] Using UCI HAR Dataset")
        train_dataset = HARDataset(root='../data/har/', split='train', download=True)
        test_dataset = HARDataset(root='../data/har/', split='test', download=True)

        if args.iid:
            user_groups = har_iid_split(train_dataset, args.num_users)
        else:
            user_groups = har_noniid_split(train_dataset, args.num_users)

    return train_dataset, test_dataset, user_groups


def har_iid_split(dataset, num_users):
    """IID split for UCI HAR dataset."""
    num_samples = len(dataset)
    all_indices = np.random.permutation(num_samples)
    items_per_user = num_samples // num_users
    user_groups = {}
    for i in range(num_users):
        start = i * items_per_user
        end = start + items_per_user if i < num_users - 1 else num_samples
        user_groups[i] = set(all_indices[start:end].tolist())
    return user_groups


def har_noniid_split(dataset, num_users, shards_per_user=2):
    """
    Non-IID split for UCI HAR dataset using shard-based partitioning.
    Each user gets shards_per_user shards, where each shard contains
    consecutive samples after sorting by label.
    """
    num_samples = len(dataset)
    labels = np.array([dataset[i][1] for i in range(num_samples)])

    num_shards = num_users * shards_per_user
    shard_size = num_samples // num_shards

    # Sort indices by label
    idxs = np.arange(num_samples)
    idxs_labels = np.vstack((idxs, labels))
    idxs_labels = idxs_labels[:, idxs_labels[1, :].argsort()]
    idxs = idxs_labels[0, :].astype(int)

    # Create shards
    idx_shard = list(range(num_shards))
    dict_users = {i: np.array([], dtype=int) for i in range(num_users)}

    for i in range(num_users):
        rand_set = set(np.random.choice(idx_shard, shards_per_user, replace=False))
        idx_shard = list(set(idx_shard) - rand_set)
        for rand in rand_set:
            start = rand * shard_size
            end = min(start + shard_size, num_samples)
            dict_users[i] = np.concatenate(
                (dict_users[i], idxs[start:end]), axis=0)
        dict_users[i] = set(dict_users[i].astype(int).tolist())

    return dict_users


# def medmnist_variable_split(dataset, num_users, min_size=800, max_size=1200):
#     """
#     随机为每个用户分配不同数量的数据（不重复），范围在 [min_size, max_size]
#     """
#     num_samples = len(dataset)
#     all_indices = np.random.permutation(num_samples)
#
#     user_groups = {}
#     idx = 0
#
#     # 随机生成每个用户的数据量（总和不能超过num_samples）
#     sizes = []
#     for _ in range(num_users):
#         sizes.append(np.random.randint(min_size, max_size + 1))
#
#     # 如果总和太大，就按比例缩放
#     total_size = sum(sizes)
#     if total_size > num_samples:
#         scale = num_samples / total_size
#         sizes = [int(s * scale) for s in sizes]
#
#     # 防止因为缩放导致最后用户数不足，补满最后一个用户
#     sizes[-1] += num_samples - sum(sizes)
#
#     for i in range(num_users):
#         user_groups[i] = set(all_indices[idx:idx + sizes[i]])
#         idx += sizes[i]
#
#     return user_groups


def average_weights(w):
    """
    Returns the average of the weights.
    """
    w_avg = copy.deepcopy(w[0])
    for key in w_avg.keys():
        for i in range(1, len(w)):
            w_avg[key] += w[i][key]
        w_avg[key] = torch.div(w_avg[key], len(w))
    return w_avg


def average_weights_contribution_based(global_model, local_weights):
    """
    按照每个本地模型与全局模型的差异来计算聚合权重，使用欧氏距离。

    参数:
        global_model: 当前全局模型（nn.Module）
        local_weights: 所有客户端的模型参数列表，每个元素是 state_dict()

    返回:
        new_global_weights: 聚合后的模型参数
        omega_list: 每个客户端的聚合权重（已归一化）
    """
    num_clients = len(local_weights)
    global_weights = global_model.state_dict()
    device = next(iter(global_weights.values())).device

    # 计算每个本地模型和全局模型的差异（Δ），再求欧氏距离
    contribution_scores = []
    for i in range(num_clients):
        delta_norm_sq = 0.0
        for key in global_weights.keys():
            delta = local_weights[i][key].float() - global_weights[key].float()
            delta_norm_sq += torch.norm(delta).item() ** 2
        contribution_scores.append(delta_norm_sq)

    # 归一化得到聚合权重 ω_i
    contrib_tensor = torch.tensor(contribution_scores, dtype=torch.float32)
    omega = contrib_tensor / contrib_tensor.sum()

    # 根据 ω_i 加权聚合参数
    new_global_weights = copy.deepcopy(local_weights[0])
    for key in new_global_weights.keys():
        new_global_weights[key] = torch.zeros_like(new_global_weights[key], dtype=torch.float32)
        for i in range(num_clients):
            new_global_weights[key] += omega[i] * local_weights[i][key].float()

    return new_global_weights, omega.tolist()

def average_weights_random(w):
    """
    Returns the weighted average of the weights with random weights for each user.
    """
    num_users = len(w)

    # 随机生成每个用户的权重（正数）
    weights = np.random.rand(num_users)
    weights = weights / np.sum(weights)  # 归一化，使得 sum(weights) = 1

    # 深拷贝第一个用户的参数作为初始化
    w_avg = copy.deepcopy(w[0])
    for key in w_avg.keys():
        w_avg[key] = w[0][key] * weights[0]
        for i in range(1, num_users):
            w_avg[key] += w[i][key] * weights[i]
    return w_avg


def average_weights_big(w, num_samples):
    """
    聚合本地模型参数，按样本数加权平均。
    :param w: List of state_dict（每个客户端的模型参数）
    :param num_samples: List of int（每个客户端对应的数据量）
    """
    total = sum(num_samples)
    w_avg = copy.deepcopy(w[0])

    for key in w_avg.keys():
        w_avg[key] = w[0][key] * (num_samples[0] / total)
        for i in range(1, len(w)):
            w_avg[key] += w[i][key] * (num_samples[i] / total)

    return w_avg


def exp_details(args):
    print('\nExperimental details:')
    print(f'    Model     : {args.model}')
    print(f'    Optimizer : {args.optimizer}')
    print(f'    Learning  : {args.lr}')
    print(f'    Global Rounds   : {args.epochs}\n')

    print('    Federated parameters:')
    if args.iid:
        print('    IID')
    else:
        print('    Non-IID')
    print(f'    Fraction of users  : {args.frac}')
    print(f'    Local Batch size   : {args.local_bs}')
    print(f'    Local Epochs       : {args.local_ep}\n')
    return
