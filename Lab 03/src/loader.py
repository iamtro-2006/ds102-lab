from __init__ import * 


def load_data(from_dir : str = BASE_DIR, split : str = "train", shuffle : bool = True, random_state=24521578) : 
    data = [] 
    label = []
    np.seed(random_state)

    from_dir = os.path.join(from_dir, split)
    print(from_dir)
    LABELS = os.listdir(from_dir)
    print(LABELS)

    label_folders = [os.path.join(from_dir, label) for label in LABELS]
    for label_folder in label_folders : 
        IMAGES = os.listdir(label_folder)
        image_files = [os.path.join(label_folder, image) for image in IMAGES]
        
        for img_file in tqdm(image_files, desc=f"Loading {os.path.basename(label_folder)}") : 
            image = cv2.imread(img_file)
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            image = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_NEAREST_EXACT)
            data.append(image)
            label.append(os.path.basename(label_folder).lower())

    if shuffle : 
        index = np.random.choice(np.arange(len(data)), replace=False, size=len(data))
        sampled_data = [data[i] for i in index]
        sampled_label = [label[i] for i in index]
        data = sampled_data
        label = sampled_label

    return np.array(data), np.array(label)