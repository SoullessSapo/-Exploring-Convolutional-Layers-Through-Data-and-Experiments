"""AWS SageMaker deployment script: Estimator configuration, training, and real-time endpoint setup."""

import os
import sagemaker
from sagemaker.pytorch import PyTorch, PyTorchModel
import boto3


def main():
    print("=== AWS SageMaker Pipeline for Convolutional Networks ===")
    
    # 1. Initialize AWS SageMaker Session
    try:
        sagemaker_session = sagemaker.Session()
        role = sagemaker.get_execution_role()
        bucket = sagemaker_session.default_bucket()
        print(f"[OK] Session initialized. Default S3 Bucket: s3://{bucket}")
    except Exception as e:
        print(f"[NOTE] Local execution detected or AWS credentials not attached: {e}")
        role = "arn:aws:iam::123456789012:role/SageMakerExecutionRole"
        bucket = "sagemaker-cifar10-experiments"

    # 2. Configure PyTorch Estimator for Cloud Training
    estimator = PyTorch(
        entry_point='sagemaker/entry_point_train.py',
        source_dir='src',
        role=role,
        framework_version='2.0.0',
        py_version='py310',
        instance_count=1,
        instance_type='ml.g4dn.xlarge',  # GPU instance
        hyperparameters={
            'epochs': 15,
            'batch-size': 64,
            'lr': 0.001
        }
    )
    
    print("\n--- Step 1: Estimator Configured ---")
    print(f"Framework: PyTorch 2.0.0 | Instance: ml.g4dn.xlarge")
    
    # 3. Model Training on S3 data (Uncomment when deploying on live AWS)
    # print("\n--- Step 2: Launching Cloud Training ---")
    # estimator.fit({'training': f's3://{bucket}/data/cifar10'})

    # 4. Deploy to Real-Time SageMaker Endpoint
    print("\n--- Step 3: Configuring Real-Time Endpoint ---")
    pytorch_model = PyTorchModel(
        model_data=f"s3://{bucket}/models/model.tar.gz",
        role=role,
        entry_point='sagemaker/inference.py',
        source_dir='src',
        framework_version='2.0.0',
        py_version='py310'
    )
    
    # predictor = pytorch_model.deploy(
    #     initial_instance_count=1,
    #     instance_type='ml.m5.large',
    #     endpoint_name='cifar10-cnn-classifier'
    # )
    # print(f"[OK] Endpoint deployed: {predictor.endpoint_name}")


if __name__ == '__main__':
    main()
