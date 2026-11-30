import os
import sys

from sklearn.metrics import multilabel_confusion_matrix
import torch
from scripts.eco_system import GenericEcoSystem
import numpy as np
from tqdm.auto import tqdm
import pandas as pd
from scripts.util import evaluate_cm_full


class EvalEcoSystem(GenericEcoSystem):
    def __init__(self, config, device, name="Trainer"):
        super().__init__(config=config, device=device, name=name)
        self.test_output_path = None
        self.pcm = None

    def eval_essentials(self):
        assert self.model is not None
        assert self.test_dataset is not None
        assert self.test_dataloader is not None
        assert self.output_model_path is not None
        assert self.num_classes is not None
        assert self.class_names is not None
        assert self.look_up_table is not None


    def set_test_output_path(self, path):
        self.test_output_path = path


    def eval_model(self, save_pred=False):
        self.eval_essentials()
        self.model.eval()
        self.pcm = np.zeros(shape=(self.num_classes, 2, 2))
        pbar = tqdm(total=len(self.test_dataloader), desc=f'Test Eval')
        with torch.no_grad():
            for i_iter_val, batch in enumerate(
                    self.test_dataloader):
                data_dict = self.move_data_to_gpu(batch)
                logit, label = self.handle_forward_pass(data_dict, train=False)

                predict_labels = torch.argmax(logit, dim=1)
                mcm = multilabel_confusion_matrix(y_true=label.cpu().numpy(), y_pred=predict_labels.cpu().numpy(),
                                                  labels=[i for i in range(self.num_classes)])
                self.pcm += mcm
                pbar.update()
                pred_np = predict_labels.cpu().numpy().reshape(-1)
                inv_labels = self.look_up_table[pred_np]
                inv_labels = inv_labels.astype(np.int32)
                if save_pred:
                    path_seq, name = self.get_seq_name_from_path(self.test_dataset.im_idx[i_iter_val])
                    path_name = name + ".label"
                    path = os.path.join(self.test_output_path, "sequences",
                                        path_seq, "predictions", path_name)
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    inv_labels.tofile(path)
                pbar.update(1)
        pbar.close()

    def print_result(self, save_result=False):
        assert self.pcm is not None
        if save_result:
            assert self.test_output_path is not None
            assert os.path.exists(self.test_output_path)
        IOUs = list()
        for i in range(0,self.num_classes):
            precision, recall, f1, iou1 = evaluate_cm_full(self.pcm[i], self.class_names[i])
            print(self.pcm[i])
            IOUs.append(iou1)
        class_jaccard = torch.tensor(np.array(IOUs))
        m_jaccard = class_jaccard.mean().item()
        if save_result:

            precision, recall, f1, iou1 = evaluate_cm_full(self.pcm[1], self.class_names[1])
            cols = ['PRECISION', 'RECALL', 'F1', 'IOU']
            data = [[precision, recall, f1, iou1]]
            df = pd.DataFrame(data=data, columns=cols)
            df.to_csv(os.path.join(self.test_output_path, 'results.csv'))
        for i, jacc in enumerate(class_jaccard):
            sys.stdout.write('{jacc:.2f} &'.format(jacc=jacc.item() * 100))
        sys.stdout.write('{jacc:.2f}'.format(jacc=m_jaccard * 100))

        sys.stdout.write('\n')
        for i in range(1,len(class_jaccard)):
            sys.stdout.write('\\bfseries{{ {name} }} &'.format(name=self.class_names[i]))
        sys.stdout.write('\n')
        sys.stdout.flush()

    def get_seq_name_from_path(self, path):
        tmps = path.split(os.path.sep)
        seq = tmps[-3]
        name = tmps[-1]
        tmps2 = name.split(".")
        name = tmps2[0]
        return seq, name

