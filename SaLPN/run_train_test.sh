name='0405_vit_fsra_in512_lpnb4_sx_adaptive_scale0_up128_CMC_dyLPN_alpha35_traintest'
data_dir_train='/home/chenquan/2023ACMworkshop/LPN-main/Dataset/University1652/train'
data_dir_val='/home/chenquan/2023ACMworkshop/LPN-main/Dataset/University1652/test'
views=2
batchsize=8
droprate=0.75
share
stride=1
h=512
w=512
val_h=512
val_w=512
lr=0.003
block=4
resnet
LPN
gpu_ids=0
alpha00=0.0
alpha05=0.5
alpha13=1.3
alpha23=2.3
alpha33=3.3
alpha35=3.5

test_dir_1="/home/chenquan/2023ACMworkshop/LPN-main/Dataset/University1652/test"
test_dir_2="/home/chenquan/2023ACMworkshop/LPN-main/Dataset/University1652/test_multiheight/Middle"
test_dir_3="/home/chenquan/2023ACMworkshop/LPN-main/Dataset/University1652/test_multiheight/Short"
test_dir_4="/home/chenquan/2023ACMworkshop/LPN-main/Dataset/University1652/test_multiheight/Short_plus25"
test_dir_5="/home/chenquan/2023ACMworkshop/LPN-main/Dataset/University1652/test_multiheight/Short_plus50"
test_dir_6="/home/chenquan/2023ACMworkshop/LPN-main/Dataset/University1652/test_multiheight/Short_plus75"
test_dir_7="/home/chenquan/2023ACMworkshop/LPN-main/Dataset/University1652/test_multiheight/Short_plus100"
test_dir_8="/home/chenquan/2023ACMworkshop/LPN-main/Dataset/University1652/test_multiheight/Short_plus150"
test_dir_9="/home/chenquan/2023ACMworkshop/LPN-main/Dataset/University1652/test_multiheight/Long"
test_dir_10="/home/chenquan/2023ACMworkshop/LPN-main/Dataset/University1652/test_multiheight/Long_plus25"
test_dir_11="/home/chenquan/2023ACMworkshop/LPN-main/Dataset/University1652/test_multiheight/Long_plus50"
test_dir_12="/home/chenquan/2023ACMworkshop/LPN-main/Dataset/University1652/test_multiheight/Long_plus75"
test_dir_13="/home/chenquan/2023ACMworkshop/LPN-main/Dataset/University1652/test_multiheight/Long_plus100"
test_dir_14="/home/chenquan/2023ACMworkshop/LPN-main/Dataset/University1652/test_multiheight/Long_plus150"


#python train_info_gem_denseLPN_wheatmap_distance_U1652.py --name $name --data_dir_train $data_dir_train --data_dir_val $data_dir_val \
#--views $views --batchsize $batchsize --droprate $droprate --share $share --stride $stride --h $h --w $w \
#--val_h $val_h --val_w $val_w --lr $lr --block $block --resnet $resnet --LPN $LPN --gpu_ids $gpu_ids --alpha $alpha35


cd model/$name
#for j in 1 2
#do
#  python test_new_wheatmap_distance_U1652.py --name $name --test_dir $test_dir_1 --mode $j --gpu_ids $gpu_ids --scale_pixel $scale_pixel
#done



for j in 2
do
  python test_new_vit_fsra_wheatmap_distance_U1652.py --name $name --test_dir $test_dir_1 --mode $j --gpu_ids $gpu_ids --alpha $alpha35
  python test_new_vit_fsra_wheatmap_distance_U1652.py --name $name --test_dir $test_dir_2 --mode $j --gpu_ids $gpu_ids --alpha $alpha35
  python test_new_vit_fsra_wheatmap_distance_U1652.py --name $name --test_dir $test_dir_3 --mode $j --gpu_ids $gpu_ids --alpha $alpha35
  python test_new_vit_fsra_wheatmap_distance_U1652.py --name $name --test_dir $test_dir_4 --mode $j --gpu_ids $gpu_ids --alpha $alpha35
  python test_new_vit_fsra_wheatmap_distance_U1652.py --name $name --test_dir $test_dir_5 --mode $j --gpu_ids $gpu_ids --alpha $alpha35
  python test_new_vit_fsra_wheatmap_distance_U1652.py --name $name --test_dir $test_dir_6 --mode $j --gpu_ids $gpu_ids --alpha $alpha35
  python test_new_vit_fsra_wheatmap_distance_U1652.py --name $name --test_dir $test_dir_7 --mode $j --gpu_ids $gpu_ids --alpha $alpha35
  python test_new_vit_fsra_wheatmap_distance_U1652.py --name $name --test_dir $test_dir_8 --mode $j --gpu_ids $gpu_ids --alpha $alpha35
  python test_new_vit_fsra_wheatmap_distance_U1652.py --name $name --test_dir $test_dir_9 --mode $j --gpu_ids $gpu_ids --alpha $alpha35
  python test_new_vit_fsra_wheatmap_distance_U1652.py --name $name --test_dir $test_dir_10 --mode $j --gpu_ids $gpu_ids --alpha $alpha35
  python test_new_vit_fsra_wheatmap_distance_U1652.py --name $name --test_dir $test_dir_11 --mode $j --gpu_ids $gpu_ids --alpha $alpha35
  python test_new_vit_fsra_wheatmap_distance_U1652.py --name $name --test_dir $test_dir_12 --mode $j --gpu_ids $gpu_ids --alpha $alpha35
  python test_new_vit_fsra_wheatmap_distance_U1652.py --name $name --test_dir $test_dir_13 --mode $j --gpu_ids $gpu_ids --alpha $alpha35
  python test_new_vit_fsra_wheatmap_distance_U1652.py --name $name --test_dir $test_dir_14 --mode $j --gpu_ids $gpu_ids --alpha $alpha35
done




