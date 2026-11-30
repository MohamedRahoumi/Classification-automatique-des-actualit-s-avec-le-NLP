from datasets import load_dataset

def load_data():
    
    dataset = load_dataset("fancyzhx/ag_news")
    print(dataset)

    # DatasetDict({
    #     train: Dataset({
    #         features: ['text', 'label'],
    #         num_rows: 120000
    #     })
    #     test: Dataset({
    #         features: ['text', 'label'],
    #         num_rows: 7600
    #     })
    # })

    return dataset

