# 1 : 1024

DATASET_NAME='our_data'
DATA_PATH='../data/'${DATASET_NAME}
MODEL_NAME='runs/'${DATASET_NAME}'_butd_region_bert'

CUDA_VISIBLE_DEVICES=2 python3 train.py \
  --data_path ${DATA_PATH} --data_name ${DATASET_NAME}\
  --logger_name ${MODEL_NAME}/log --model_name ${MODEL_NAME} \
  --num_epochs=45 --lr_update=20 --learning_rate=.0003 --precomp_enc_type basic --workers 10 \
  --log_step 200 --embed_size 1024 --batch_size 8 --eval_div 10


