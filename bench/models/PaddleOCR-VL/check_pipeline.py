"""Check Paddle or initialize the pipeline from a spawn-safe file entry point."""
import argparse
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--warmup', action='store_true')
    args = parser.parse_args()

    if args.warmup:
        from paddleocr import PaddleOCRVL

        pipeline = PaddleOCRVL(
            pipeline_version='v1.8',
            device=os.environ.get('PIPELINE_DEVICE', 'gpu:0'),
            use_layout_deform=True,
            vl_rec_backend='vllm-server',
            vl_rec_server_url=os.environ.get('VL_SERVER_URL', 'http://localhost:8000/v1'),
        )
        print('流水线初始化完成。')
    else:
        import paddle
        from paddleocr import PaddleOCRVL

        print('Paddle:', paddle.__version__)
        print('CUDA build:', paddle.is_compiled_with_cuda())
        paddle.utils.run_check()


if __name__ == '__main__':
    main()
