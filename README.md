# SynFFM

## 1 Environment
```
conda create --n synffm python=3.10
conda activate synffm
pip install -r requirements.txt
```

## 2 Training

```
python train.py --config configs/synffm.yaml --model SynFFM
```

## 3 Sampling

```
python sample.py \
       --config configs/synffm.yaml \
       --checkpoint model_path \
       --samples samples \
       --model SynFFM \
       --mode test
```
## 4 Evaluation

Download Molecular Transformer [link](https://github.com/pschwllr/MolecularTransformer)

Then

```
python ./metrics/round_trip.py --csv_file data_path --csv_out output_path --mol_trans_dir MolecularTransformer_path
```

