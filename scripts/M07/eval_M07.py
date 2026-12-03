#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import argparse
import sys

import numpy as np
import torch
import yaml

import warnings

from datasets.snowy_scenes import FusedDataSetSimplified
from models import MidFusedOutDetM06
from scripts.deterministic import configure_randomness
from scripts.eco_system import EvalEcoSystem

warnings.filterwarnings("ignore")


class M07Evaluator(EvalEcoSystem):
    def __init__(self, config, device, name="M07 Eval"):
        super().__init__(config, device, name)

    def handle_forward_pass(self, data_dict, train=True):
        label = data_dict['mapped_label'].long().view(-1)
        if train:
            logit, indices = self.model(data_dict, ther_as_rgb=True)
        else:
            (logit, _), indices = self.model(data_dict, ther_as_rgb=True)
        logit = logit[indices]
        label = label[indices]
        return logit, label


def main(args):
    model_save_path = args.model_save_path
    device = torch.device(args.device)
    dilate = 1

    with open(args.label_config, 'r') as stream:
        config = yaml.safe_load(stream)

    config['test_batch_size'] = args.test_batch_size

    # create evaluator
    eval_engine = M07Evaluator(config=config, device=device, name="M07 Evaluator")

    model = MidFusedOutDetM06(num_classes=eval_engine.num_classes, rgb_in_channel=3, kernel_size=args.K, depth=1,
                              dilate=1, ther_feat_size=0, width=256)
    model = model.to(device)
    if os.path.exists(model_save_path):
        model.load_state_dict(torch.load(model_save_path))
    else:
        raise ValueError()
    # add model patha nd model to evaluator
    eval_engine.set_output_model_path(model_save_path)
    eval_engine.set_model(model)

    # prepare dataset
    tree_k = int(np.round(args.K * args.K))
    test_dataset = FusedDataSetSimplified(data_root=args.data_dir, data_set='test', device=device, k=tree_k,
                                          recalculate=False, drop_thermal=False, drop_rgb=False, falling_only=False,
                                          label_conf='../../datasets/binary_desnow_rs.yaml', limit=None)

    # add dataset to evaluator
    eval_engine.set_test_dataset(test_dataset)
    # set the output path
    eval_engine.set_test_output_path(args.test_output_path)
    # evaluate the model, the results will be in self.pcm
    eval_engine.eval_model()
    # print the results
    eval_engine.print_result(save_result=False)


if __name__ == '__main__':
    # Testing settings
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('-d', '--data_dir', default='/var/local/home/aburai/DATA/ROADVIEW5k')
    parser.add_argument("-label_config", type=str, default='../../datasets/binary_desnow_rs.yaml')
    parser.add_argument('-p', '--model_save_path',
                        default='/var/local/home/aburai/DATA/Fusion_Exp/MID/RS5K/3D_OutDet_PT/outdet.pt')
    parser.add_argument('-o', '--test_output_path',
                        default='/var/local/home/aburai/DATA/exp_2025/bin_seg/RS5K/3D_OutDet/outputs')

    parser.add_argument('--device', type=str, default='cuda:1', help='validation interval (default: 4000)')
    parser.add_argument('--K', type=int, default=3, help='batch size for training (default: 2)')

    parser.add_argument('--test_batch_size', type=int, default=1, help='batch size for training (default: 1)')

    parser.add_argument(
        '--desnow_root', '-dr',
        type=str,
        default=None,
        help='Set this if you want to use the Uncertainty Version'
    )
    parser.add_argument("--pred_folder",
                        type=str,
                        default=None)
    parser.add_argument('--snow_label',
                        type=int,
                        default=None)

    parser.add_argument('--save_pred', type=bool, default=False)
    args = parser.parse_args()

    print(' '.join(sys.argv))
    print(args)
    torch.backends.cuda.matmul.allow_tf32 = True
    configure_randomness(12345)
    main(args)
