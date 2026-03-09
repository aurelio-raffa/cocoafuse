import os

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from src import root_path


def load_data(
        input_path: str = 'data/abalone',
        target: str = 'rings',
        features: str = 'length\nwhole_weight\nshell_weight',
        test_size: float = 0.5,  # test size
        log_target_transform: bool = True,
        seed: int = 42
):
    np.random.seed(seed)

    # load data
    # Attribute information:
    #
    #    Given is the attribute name, attribute type, the measurement unit and a
    #    brief description.  The number of rings is the value to predict: either
    #    as a continuous value or as a classification problem.
    #
    # 	Name		    Data Type	Meas.	Description
    # 	----		    ---------	-----	-----------
    # 	Sex		        nominal			    M, F, and I (infant)
    # 	Length		    continuous	mm	    Longest shell measurement
    # 	Diameter	    continuous	mm	    perpendicular to length
    # 	Height		    continuous	mm	    with meat in shell
    # 	Whole weight	continuous	grams	whole abalone
    # 	Shucked weight	continuous	grams	weight of meat
    # 	Viscera weight	continuous	grams	gut weight (after bleeding)
    # 	Shell weight	continuous	grams	after being dried
    # 	Rings		    integer			    +1.5 gives the age in years
    dataset = pd.read_csv(os.path.join(root_path, input_path, 'abalone.data'))
    feature_names = features.split('\n')

    # print(dataset)
    # dataset.loc[:, target] = np.log(dataset[target])
    #
    # import seaborn as sns
    # import matplotlib.pyplot as plt
    # sns.pairplot(data=dataset.loc[:, [target, 'sex'] + feature_names], hue='sex')
    # plt.show()
    #
    # sns.catplot(dataset, x='sex', y=target)
    # plt.show()
    #
    # dataset = dataset.loc[:, [target] + features.split('\n')]

    # preprocessing (scaling, renaming)
    dataset = dataset.loc[:, [target] + feature_names]
    if log_target_transform:
        dataset.loc[:, target] = np.log(dataset[target])
    dataset.loc[:, feature_names] = MinMaxScaler().fit_transform(dataset.loc[:, feature_names].to_numpy())
    dataset.rename(columns={target: f'y.{target}'}, inplace=True)
    dataset.rename(columns={feat: f'x.{feat}' for feat in feature_names}, inplace=True)

    # splitting data
    training_data, test_data = train_test_split(dataset, test_size=test_size, shuffle=True)

    return training_data, test_data
#
# if __name__ == '__main__':
#     load_data()