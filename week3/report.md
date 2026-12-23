# Quiz1:準備資料集  
### 我去kaggle找CIFAR-10資料集，[CIFAR-10](https://www.kaggle.com/competitions/cifar-10/data)  
### 這是影像分類問題，共有十個類別，分別是airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck  
### train一共有50000張32*32的rgb image，我從裡面隨機分出5000張做為validation，kaggle上有test，但是沒有答案可以對照，只能從train裡面分出來

# Quiz2
### 我的plainCNN: **epoch=40**
Test Top-1 Accuracy: 73.36%  
Test Top-5 Accuracy: 97.24%

### Resnet-50: **epoch=10**
Test Top-1 Accuracy: 81.96%  
Test Top-5 Accuracy: 99.12%

### plainCNN的預測結果：/data/test_predictions.csv  
### Resnet-50的預測結果：/data/resnet50_predictions.csv  

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Model</th>
      <th>Top-1 Accuracy (%)</th>
      <th>Top-5 Accuracy (%)</th>
      <th>Macro-AUC</th>
      <th>Total Parameters</th>
      <th>Trainable Parameters</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Resnet50</td>
      <td>82.24</td>
      <td>99.18</td>
      <td>0.983692</td>
      <td>23528522</td>
      <td>20490</td>
    </tr>
  </tbody>
</table>
</div>

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Model</th>
      <th>Top-1 Accuracy (%)</th>
      <th>Top-5 Accuracy (%)</th>
      <th>Macro-AUC</th>
      <th>Total Parameters</th>
      <th>Trainable Parameters</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>PlainCNN</td>
      <td>73.36</td>
      <td>97.92</td>
      <td>0.962025</td>
      <td>666538</td>
      <td>666538</td>
    </tr>
  </tbody>
</table>
</div>

<img src=./plaincnn_roc.png width=500>
<img src=./resnet50_roc.png width=500>
