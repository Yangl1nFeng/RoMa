# 1 : 1024

DATASET_NAME='scanrefer'
DATA_PATH='../data/'${DATASET_NAME}
MODEL_NAME='runs/'${DATASET_NAME}'_butd_region_bert'

CUDA_VISIBLE_DEVICES=3 python3 train.py \
  --data_path ${DATA_PATH} --data_name ${DATASET_NAME}\
  --logger_name ${MODEL_NAME}/log --model_name ${MODEL_NAME} \
  --num_epochs=30 --lr_update=14 --learning_rate=.0003 --precomp_enc_type basic --workers 10 \
  --log_step 200 --embed_size 1024 --batch_size 8 


