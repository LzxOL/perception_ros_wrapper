import warnings
import argparse
import os
import sys
from loguru import logger
code_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(f'{code_dir}/../')
import omegaconf
import yaml
import torch
import pdb
import onnx
import onnxsim
from omegaconf import OmegaConf
from core.foundation_stereo import FoundationStereo


class FoundationStereoOnnx(FoundationStereo):
    def __init__(self, args):
        super().__init__(args)

    @torch.no_grad()
    def forward(self, left, right):
        """ Removes extra outputs and hyper-parameters """
        with torch.amp.autocast('cuda', enabled=True):
            disp = FoundationStereo.forward(
                self, left, right, iters=self.args.valid_iters, test_mode=True)
        return disp


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--save_path', type=str,
                        default=f'{code_dir}/../weights/vit_s/model.onnx', help='Path to save results.')
    parser.add_argument(
        '--ckpt_dir', default=f'{code_dir}/../weights/vit_s/model.pth', type=str, help='pretrained model path')
    parser.add_argument('--height', type=int, default=384)
    parser.add_argument('--width', type=int, default=480)
    parser.add_argument('--valid_iters', type=int, default=16,
                        help='number of flow-field updates during forward pass')
    parser.add_argument('--simplify', action='store_true',
                        help='simplify the ONNX model')

    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    save_path = args.save_path.split(
        ".onnx")[0] + f"_val{args.valid_iters}_w{args.width}_h{args.height}.onnx"

    torch.autograd.set_grad_enabled(False)

    ckpt_dir = args.ckpt_dir
    cfg = OmegaConf.load(f'{os.path.dirname(ckpt_dir)}/cfg.yaml')
    for k in args.__dict__:
        cfg[k] = args.__dict__[k]
    args = OmegaConf.create(cfg)
    logger.info(f"args:\n{args}")
    logger.info(f"Using pretrained model from {ckpt_dir}")
    model = FoundationStereoOnnx(cfg)
    ckpt = torch.load(ckpt_dir, weights_only=False)
    logger.info(
        f"ckpt global_step:{ckpt['global_step']}, epoch:{ckpt['epoch']}")
    model.load_state_dict(ckpt['model'])
    model.cuda()
    model.eval()

    # Explicitly set all normalization layers to eval mode
    for module in model.modules():
        if isinstance(module, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d,
                               torch.nn.InstanceNorm1d, torch.nn.InstanceNorm2d, torch.nn.InstanceNorm3d,
                               torch.nn.GroupNorm, torch.nn.LayerNorm)):
            module.eval()

    left_img = torch.randn(1, 3, args.height, args.width).cuda().float()
    right_img = torch.randn(1, 3, args.height, args.width).cuda().float()

    # Export with explicit training mode setting
    with torch.no_grad():
        torch.onnx.export(
            model,
            (left_img, right_img),
            save_path,
            export_params=True,
            opset_version=16,
            do_constant_folding=True,
            input_names=['left', 'right'],
            output_names=['disp'],
            dynamic_axes={
                'left': {0: 'batch_size'},
                'right': {0: 'batch_size'},
                'disp': {0: 'batch_size'}
            },
            training=torch.onnx.TrainingMode.EVAL,
        )

    logger.info(f"ONNX model exported to {save_path}")

    if args.simplify:
        logger.info("Simplifying ONNX model...")
        try:
            onnx_model = onnx.load(save_path)
            simplified_model, check = onnxsim.simplify(onnx_model)

            if check:
                logger.info("Model simplification successful")
                # Save the simplified model with a different name or overwrite the original
                simplified_path = save_path.replace(
                    '.onnx', '_sim.onnx')
                onnx.save(simplified_model, simplified_path)
                logger.info(
                    f"Simplified ONNX model saved to {simplified_path}")
            else:
                logger.warning(
                    "Model simplification failed - keeping original model")

        except Exception as e:
            logger.error(f"Error during model simplification: {e}")
            logger.info("Keeping original ONNX model")
