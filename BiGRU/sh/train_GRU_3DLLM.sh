DATASET_NAME='3DLLM'
DATA_PATH='../data/'${DATASET_NAME}
VOCAB_PATH='../vocab/'
MODEL_NAME='runs/'${DATASET_NAME}'_butd_ESAregion_bigru'

CUDA_VISIBLE_DEVICES=3 python3 train.py \
  --data_path ${DATA_PATH} --data_name ${DATASET_NAME} --vocab_path ${VOCAB_PATH}\
  --logger_name ${MODEL_NAME}/log --model_name ${MODEL_NAME} \
  --num_epochs=30 --lr_update=14 --learning_rate=.0003  --workers 10 \
  --log_step 200 --embed_size 1024 --vse_mean_warmup_epochs 3 --batch_size 8 --hardnum 2 --eval_div 2 --max_violation
 
 
 