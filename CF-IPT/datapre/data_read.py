import scipy.io as sio
import numpy as np
from sklearn.decomposition import PCA
from datapre.build_EMP import build_emp

def pca_whitening(image, number_of_pc):
    shape = image.shape
    image = np.reshape(image, [shape[0]*shape[1], shape[2]])
    number_of_rows = shape[0]
    number_of_columns = shape[1]
    pca = PCA(n_components = number_of_pc)
    image = pca.fit_transform(image)
    pc_images = np.zeros(shape=(number_of_rows, number_of_columns, number_of_pc),dtype=np.float32)
    for i in range(number_of_pc):
        pc_images[:, :, i] = np.reshape(image[:, i], (number_of_rows, number_of_columns))
    return pc_images

def load_data(dataset):
    if dataset == 'Trento':
        image_file_HSI = r'../HSI_Trento.mat'
        image_file_LiDAR = r'../Lidar_Trento.mat'
        label_file_tr = r'../GT_Trento.mat'
        label_file_ts = r'../TrLabel.mat'
        image_data_HSI = sio.loadmat(image_file_HSI)
        image_data_LiDAR = sio.loadmat(image_file_LiDAR)
        label_data_tr = sio.loadmat(label_file_tr) 
        label_data_ts = sio.loadmat(label_file_ts)
        image_HSI = image_data_HSI['HSI_Trento']
        image_LiDAR = image_data_LiDAR['Lidar_Trento']
        label = label_data_tr['GT_Trento']
    elif dataset == '2013houston':
        image_file_HSI = r'../HSI_data.mat'
        image_file_LiDAR = r'../LiDAR_data.mat'
        label_file_tr = r'../All_Label.mat'
        # label_file_ts = r'./Houston2013/TSLabel.mat'
        image_data_HSI = sio.loadmat(image_file_HSI)
        image_data_LiDAR = sio.loadmat(image_file_LiDAR)
        label_data_tr = sio.loadmat(label_file_tr)
        # label_data_ts = sio.loadmat(label_file_ts)
        image_HSI = image_data_HSI['HSI_data']
        image_LiDAR = image_data_LiDAR['LiDAR_data']
        # image_LiDAR = np.transpose(image_LiDAR,(1,2,0))
        label = label_data_tr['All_Label']
    elif dataset == 'Muufl':
        image_file_HSI = r'../Muufl/HSI_data.mat'
        image_file_LiDAR = r'../Muufl/LiDAR_data.mat'
        label_file = r'../Muufl/All_Label.mat'
        image_data_HSI = sio.loadmat(image_file_HSI)
        image_data_LiDAR = sio.loadmat(image_file_LiDAR)
        label_data = sio.loadmat(label_file)
        image_HSI = image_data_HSI['HSI_data']
        image_LiDAR = image_data_LiDAR['LiDAR_data']
        label = label_data['All_Label']
    elif dataset == 'Augsburg':
        image_file_HSI = r'../HSI_data.mat'
        image_file_LiDAR = r'../SAR_data.mat'
        label_file = r'../All_Label.mat'
        image_data_HSI = sio.loadmat(image_file_HSI)
        image_data_LiDAR = sio.loadmat(image_file_LiDAR)
        label_data = sio.loadmat(label_file)
        image_HSI = image_data_HSI['HSI_data']
        image_LiDAR = image_data_LiDAR['SAR_data']
        label = label_data['All_Label']
    elif dataset == 'Berlin':
        image_file_HSI = r'../HSI_data.mat'
        image_file_LiDAR = r'../SAR_data.mat'
        label_file = r'../All_Label.mat'
        image_data_HSI = sio.loadmat(image_file_HSI)
        image_data_LiDAR = sio.loadmat(image_file_LiDAR)
        label_data = sio.loadmat(label_file)
        image_HSI = image_data_HSI['HSI_data']
        image_LiDAR = image_data_LiDAR['TrainImage']
        label = label_data['All_Label']
    else:
        raise Exception('dataset does not find')
    image_HSI = image_HSI.astype(np.float32)
    image_LiDAR = image_LiDAR.astype(np.float32)
    label = label.astype(np.int64)
    return image_HSI, image_LiDAR, label
 
def read_numbers_from_file(file_path):
    data = []
    with open(file_path, 'r') as file:
        for line in file:
            parts = line.strip().split()
            if len(parts) == 2:
                value = int(parts[1])
                data.append(value)
    data_array = np.array(data)

    return data_array



def readdata(type, dataset, windowsize, train_num, val_num, num,proportion):

    or_image_HSI, or_image_LiDAR, or_label = load_data(dataset)
    halfsize = int((windowsize-1)/2)
    number_class = np.max(or_label).astype(np.int64)
    if or_image_LiDAR.ndim < 3:
        or_image_LiDAR = np.expand_dims(or_image_LiDAR, 2)
    image = np.pad(or_image_HSI, ((halfsize, halfsize), (halfsize, halfsize), (0, 0)), 'edge')
    image_LiDAR = np.pad(or_image_LiDAR, ((halfsize, halfsize), (halfsize, halfsize), (0, 0)), 'edge')
    label = np.pad(or_label, ((halfsize, halfsize), (halfsize, halfsize)), 'constant',constant_values=0)

    if type == 'PCA':
        image1 = pca_whitening(image, number_of_pc = 30)
        image_LiDAR1 = np.copy(image_LiDAR)
    elif type == 'EMP':
        image1 = pca_whitening(image, number_of_pc = 60)
        num_openings_closings = 3
        emp_image = build_emp(base_image=image1, num_openings_closings=num_openings_closings)
        image1 = emp_image
        image_LiDAR1 = np.copy(image_LiDAR)
    elif type == 'none':
        image1 = np.copy(image)
        image_LiDAR1 = np.copy(image_LiDAR)
    else:
        raise Exception('type does not find')
    image = (image1 - np.min(image1)) / (np.max(image1) - np.min(image1))
    image_LiDAR = (image_LiDAR1 - np.min(image_LiDAR1)) / (np.max(image_LiDAR1) - np.min(image_LiDAR1))
        
    
    n = np.zeros(number_class,dtype=np.int64)
    for i in range(number_class):
        temprow, tempcol = np.where(label == i + 1)
        n[i] = len(temprow)
    total_num = np.sum(n)
    if train_num > 0:
        nTrain_perClass = np.ones(number_class,dtype=np.int64) * train_num
        for i in range(number_class):
            if n[i] <=  nTrain_perClass[i]:
                nTrain_perClass[i] = 15
        nvalid_perClass = val_num * n
        nvalid_perClass = nvalid_perClass.astype(np.int32)

    elif train_num == -1:

        file_path = '../classname/num_' + dataset + '.txt'
        nTrain_perClass = read_numbers_from_file(file_path)
        nvalid_perClass = val_num * n
        nvalid_perClass = n - nTrain_perClass
        nvalid_perClass = nvalid_perClass.astype(np.int32)

    elif train_num == 0:
        nTrain_perClass = np.ones(number_class, dtype=np.int64)

        for i in range(number_class):
            nTrain_perClass[i] = proportion * n[i]
        nvalid_perClass = val_num * n
        nvalid_perClass = n - nTrain_perClass
        nvalid_perClass = nvalid_perClass.astype(np.int32)
    index = []
    flag = 0
    fl = 0
    bands = np.size(image,2)
    bands_LIDAR = np.size(image_LiDAR,2)
    validation_image = np.zeros([np.sum(nvalid_perClass), windowsize, windowsize, bands], dtype=np.float32)
    validation_image_LIDAR = np.zeros([np.sum(nvalid_perClass), windowsize, windowsize, bands_LIDAR], dtype=np.float32)
    validation_label = np.zeros(np.sum(nvalid_perClass), dtype=np.int64)
    train_image = np.zeros([np.sum(nTrain_perClass), windowsize, windowsize, bands], dtype=np.float32)
    train_image_LIDAR = np.zeros([np.sum(nTrain_perClass), windowsize, windowsize, bands_LIDAR], dtype=np.float32)
    train_label = np.zeros(np.sum(nTrain_perClass),dtype=np.int64)
    train_index = np.zeros([np.sum(nTrain_perClass), 2], dtype = np.int32)              
    val_index =  np.zeros([np.sum(nvalid_perClass), 2], dtype = np.int32)
    for i in range(number_class):
        temprow, tempcol = np.where(label == i + 1)
        matrix = np.zeros([len(temprow),2], dtype=np.int64)
        matrix[:,0] = temprow
        matrix[:,1] = tempcol
        np.random.seed(num)
        np.random.shuffle(matrix)

        temprow = matrix[:,0]
        tempcol = matrix[:,1]
        index.append(matrix)

        for j in range(nTrain_perClass[i]):
            train_image[flag + j, :, :, :] = image[(temprow[j] - halfsize):(temprow[j] + halfsize + 1),
                                            (tempcol[j] - halfsize):(tempcol[j] + halfsize + 1)]
            train_image_LIDAR[flag + j, :, :, :] = image_LiDAR[(temprow[j] - halfsize):(temprow[j] + halfsize + 1),
                                            (tempcol[j] - halfsize):(tempcol[j] + halfsize + 1)]
            train_label[flag + j] = i
            train_index[flag + j] = matrix[j,:]
        flag = flag + nTrain_perClass[i]
        for j in range(nTrain_perClass[i], nTrain_perClass[i] + nvalid_perClass[i]):
            validation_image[fl + j-nTrain_perClass[i], :, :,:] = image[(temprow[j] - halfsize):(temprow[j] + halfsize + 1),
                                                   (tempcol[j] - halfsize):(tempcol[j] + halfsize + 1)]
            validation_image_LIDAR[fl + j-nTrain_perClass[i], :, :,:] = image_LiDAR[(temprow[j] - halfsize):(temprow[j] + halfsize + 1),
                                                   (tempcol[j] - halfsize):(tempcol[j] + halfsize + 1)]
            validation_label[fl + j-nTrain_perClass[i] ] = i
            val_index[fl + j-nTrain_perClass[i]] = matrix[j,:]
        fl =fl + nvalid_perClass[i]
    return train_image, train_image_LIDAR, train_label, validation_image, validation_image_LIDAR, validation_label,\
           nTrain_perClass, nvalid_perClass,train_index, val_index, index, image, image_LiDAR, label,total_num
