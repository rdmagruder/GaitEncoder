import wandb


def initialize_wandb(project_name = "Gait VAE", key='37592338ba8a67662e97a45da685a67744d7d823'):
    wandb.login(key=key)
    sweep_config = {
        'method': 'random'
    }

    metric = {
        'name': 'loss',
        'goal': 'minimize'
    }

    sweep_config['metric'] = metric

    parameters_dict = {  # This is to run a sweep. Random values from defined below will be evaluated.
        'optimizer': {
            'values': ['adam', 'adamW']},
        'AE_dropout': {
            'values': [0.01,0.05, 0.1, 0.12]},
        'z_size': {
            'values': [3, 5, 10, 20, 25, 40]},
        'split': {
            'value': [0.7, 0.2, 0.1]},
        'epochs': {
            'value': 30},
        'classes': {
            'value': 3},
        'weight_decay': {
            'values': [1e-6, 1e-7, 1e-8]},
        'hidden_layers': {
            'values': [[300, 200], [300, 300, 300],
                       [400, 300, 200], [300, 200, 100],
                       [300, 250, 200, 150], [256, 128, 64],
                       [512, 256, 128]]},
        'hidden_lstm_dim': {
            'values': [10, 20, 32]},
        'hidden_lstm_layers': {
            'values': [1, 2]},
        'lstm_dropout': {
            'values': [0.1, 0.3, 0.4]},
    }

    sweep_config['parameters'] = parameters_dict
    parameters_dict.update({
        'learning_rate': {
            'values': [1e-3, 1e-4, 5e-4]},
        # 'batch_size': {
        #     # integers between 32 and 256
        #     # with evenly-distributed logarithms
        #     'distribution': 'q_log_uniform_values',
        #     'q': 32, #step size
        #     'min': 64,
        #     'max': 256,
        #   }
        'batch_size': {
            'value': 64}
    })

    sweep_id = wandb.sweep(sweep_config, project=project_name)
    return wandb, sweep_id

#having all gait cycles does not improve the model. It is better to have a few gait cycles to avoid overfitting.
def initialize_wandb_VanillaVAE_withClassifier(project_name = "Gait VAE", key='37592338ba8a67662e97a45da685a67744d7d823'):
    wandb.login(key=key)
    sweep_config = {
        'method': 'random'
    }

    metric = {
        'name': 'loss',
        'goal': 'minimize'
    }

    sweep_config['metric'] = metric

    parameters_dict = { #This is to run a sweep. Random values from defined below will be evaluated.
        'optimizer': {
            'values': ['adam', 'adamW']},
        'AE_dropout': {
            'values': [0, 0.01, 0.05]},
        'z_size': {
            'values': [50, 75]},
        'split':{
            'value': [0.7, 0.2, 0.1]},
        'epochs':{
            'value': 1},
        'classes':{
            'value': 3},
        'weight_decay':{
            'value': 1e-7},
        'hidden_layers':{
            'values': [[256, 256], [200, 100], [200]]},#[[256, 128, 64], [128, 64, 32], [100, 50, 25], [100, 50, 50 ,25]]},
        # [3000, 2000, 1000, 500]
    }

    sweep_config['parameters'] = parameters_dict
    parameters_dict.update({
        'learning_rate': {
            'values': [1e-3, 9e-4, 8e-4, 7e-4, 6e-4, 5e-4]},
            #[1e-3, 2.5e-4, 5e-4, 7.5e-4, 1e-4, 2.5e-5, 5e-5, 7.5e-5, 1e-5]},#, 5e-5, 1e-5, 5e-6, 1e-6, 5e-7, 1e-7]},
        # 'batch_size': {
        #     # integers between 32 and 256
        #     # with evenly-distributed logarithms
        #     'distribution': 'q_log_uniform_values',
        #     'q': 32, #step size
        #     'min': 64,
        #     'max': 256,
        #   }
        'batch_size': {
            'value': 64}
    })

    sweep_id = wandb.sweep(sweep_config, project=project_name)
    return wandb, sweep_id

def initialize_wandb_wide_search(project_name="Gait VAE", key='37592338ba8a67662e97a45da685a67744d7d823'):
    wandb.login(key=key)
    sweep_config = {
        'method': 'random'
    }

    metric = {
        'name': 'loss',
        'goal': 'minimize'
    }

    sweep_config['metric'] = metric

    parameters_dict = { #This is to run a sweep. Random values from defined below will be evaluated.
        'optimizer': {
            'values': ['adam', 'adamW']},
        'AE_dropout': {
            'values': [0, 0.1, 0.4]},
        'z_size': {
            'values': [20, 50, 64]},
        'split':{
            'value': [0.7, 0.2, 0.1]},
        'epochs':{
            'values': [25, 30, 40]},
        'classes':{
            'value': 3},
        'weight_decay':{
            'value': 1e-6},
        'hidden_layers':{
            'values': [[300, 200], [300, 300, 300], [1000, 500, 250],
                       [400, 300, 200],  [300, 250, 200, 150],
                       [512, 256, 128]]},
        'hidden_lstm_dim':{
            'values': [10, 20, 32, 64]},
        'hidden_lstm_layers':{
            'values': [1, 2, 4]},
        'lstm_dropout':{
            'values': [0.1, 0.2, 0.3, 0.4]},
        'conv_kernels':{
            'values': [[3, 5, 7, 9], [3, 5, 7], [3, 5],
                       [3, 3, 3], [5, 5, 5], [3, 7]]},
        'timepoint_mask':{
            'values': [0, 0.1, 0.2, 0.4]},
        'num_joint_masks':{
            'values': [4, 8]},
        'B_value':{
            'value': 4},
        'GS_loss_scale':{
            'value': 1000},
        'gs_scale':{
            'value': 1},
    }

    sweep_config['parameters'] = parameters_dict
    parameters_dict.update({
        'learning_rate': {
            'values': [5e-3, 1e-3, 5e-4, 1e-4, 5e-5]},
        # 'batch_size': {
        #     # integers between 32 and 256
        #     # with evenly-distributed logarithms
        #     'distribution': 'q_log_uniform_values',
        #     'q': 32, #step size
        #     'min': 64,
        #     'max': 256,
        #   }
        'batch_size': {
            'value': [32]}
    })

    sweep_id = wandb.sweep(sweep_config, project=project_name)
    return wandb, sweep_id

def initialize_wandb_specifics(project_name="Gait VAE", key='37592338ba8a67662e97a45da685a67744d7d823'):
    wandb.login(key=key)
    sweep_config = {
        'method': 'grid'
    }

    metric = {
        'name': 'loss',
        'goal': 'minimize'
    }

    sweep_config['metric'] = metric

    parameters_dict = {  # This is to run a sweep. Random values from defined below will be evaluated.
        'optimizer': {
            'value': 'adam'},
        'AE_dropout': {
            'value': 0.4},
        'z_size': {
            'value': 64},
        'split': {
            'value': [0.7, 0.2, 0.1]},
        'epochs': {
            'value': 1000},
        'classes': {
            'value': 3},
        'weight_decay': {
            'value': 1e-6},
        'hidden_layers': {
            'value': [300, 300, 300]},
        'hidden_lstm_dim': {
            'value': 32},
        'hidden_lstm_layers': {
            'value': 2},
        'lstm_dropout': {
            'value': 0.4},
        'conv_kernels': {
            'value': [5, 5, 5]},
        'timepoint_mask': {
            'value': 0.3},
        'num_joint_masks': {
            'value': 8},
        'B_value': {
            'value': 4},#[0, 1, 4, 10]},
        'GS_loss_scale': {
            'value': 10},#[10, 100, 1000]},
        'gs_scale': {
            'value': 1},#0.1 is not reconstructing with variance, 10 is too disperse
        'expand_conv_features': {
            'values': [True, False]},
    }

    sweep_config['parameters'] = parameters_dict
    parameters_dict.update({
        'learning_rate': {
            'value': 1e-4},
        # 'batch_size': {
        #     # integers between 32 and 256
        #     # with evenly-distributed logarithms
        #     'distribution': 'q_log_uniform_values',
        #     'q': 32, #step size
        #     'min': 64,
        #     'max': 256,
        #   }
        'batch_size': {
            'value': [32]}
    })

    sweep_id = wandb.sweep(sweep_config, project=project_name)
    return wandb, sweep_id


def initialize_wandb_linear(project_name="Gait VAE", key='37592338ba8a67662e97a45da685a67744d7d823'):
    wandb.login(key=key)
    sweep_config = {
        'method': 'grid'
    }
    metric = {
        'name': 'loss',
        'goal': 'minimize'
    }
    sweep_config['metric'] = metric

    parameters_dict = {  # This is to run a sweep. Random values from defined below will be evaluated.
        'optimizer': {
            'value': 'adam'}, #best is adam
        'split': {
            'value': [0.7, 0.2, 0.1]},
        'epochs': {
            'value': 20}, #best is 100
        'classes': {
            'value': 3},
        'weight_decay': {
            'value': 1e-6},
        'learning_rate': {
            'values': [1e-2, 1e-3, 1e-4]}, #best is 1e-3
        'batch_size': {
            'value': [64]}
    }
    sweep_config['parameters'] = parameters_dict
    sweep_id = wandb.sweep(sweep_config, project=project_name)
    return wandb, sweep_id

def initialize_wandb_MLP(project_name="Gait VAE", key='37592338ba8a67662e97a45da685a67744d7d823'):
    wandb.login(key=key)
    sweep_config = {
        'method': 'grid'
    }
    metric = {
        'name': 'loss',
        'goal': 'minimize'
    }
    sweep_config['metric'] = metric

    parameters_dict = {  # This is to run a sweep. Random values from defined below will be evaluated.
        # All the parameters that are going to be evaluated
        'optimizer': {
            'value': 'adam'},
        'split': {
            'value': [0.7, 0.2, 0.1]},
        'epochs': {
            'values': [20, 50]},
        'classes': {
            'value': 3},
        'weight_decay': {
            'value': 1e-6},
        'learning_rate': {
            'values': [1e-3, 1e-4, 1e-5]},
        'batch_size': {
            'value': [64]},

        'hidden_layers': {
            'values': [[480, 120, 30],
                       [960, 480, 240, 120, 60, 30, 10]]},
        'AE_dropout': {
            'value': .4},
        'num_joint_masks': {
            'value': 0},
        'timepoint_mask': {
            'value': .1},
    }
    sweep_config['parameters'] = parameters_dict
    sweep_id = wandb.sweep(sweep_config, project=project_name)
    return wandb, sweep_id

def initialize_wandb_VAE(project_name="Gait VAE", key='37592338ba8a67662e97a45da685a67744d7d823'):
    wandb.login(key=key)
    sweep_config = {
        'method': 'grid'
    }
    metric = {
        'name': 'loss',
        'goal': 'minimize'
    }
    sweep_config['metric'] = metric

    parameters_dict = {  # This is to run a sweep. Random values from defined below will be evaluated.
        # All the parameters that are going to be evaluated
        'optimizer': {
            'value': 'adam'},
        'split': {
            'value': [0.7, 0.2, 0.1]},
        'epochs': {
            'value': 100},
        'classes': {
            'value': 3},
        'weight_decay': {
            'value': 1e-6},
        'learning_rate': {
            'values': [1e-3, 5e-4, 1e-4]},
        'batch_size': {
            'value': [64]},

        'hidden_layers': {
            'values':  [[256, 128, 64], [256, 256, 256],[128, 64]]},
        'AE_dropout': {
            'value': 0.4},
        'num_joint_masks': {
            'value': 4},
        'timepoint_mask': {
            'values': [0.1, 0.4]},

        'z_size': {
            'value':  16},
        'B_value': {
            'value': 10},
        'CE_value': {
            'value': .1},
        'MSE_value': {
            'value': 1},
    }
    sweep_config['parameters'] = parameters_dict
    sweep_id = wandb.sweep(sweep_config, project=project_name)
    return wandb, sweep_id

def initialize_wandb_TemporalVAE(project_name="Gait VAE", key='37592338ba8a67662e97a45da685a67744d7d823'):
    wandb.login(key=key)
    sweep_config = {
        'method': 'random'
    }
    metric = {
        'name': 'loss',
        'goal': 'minimize'
    }
    sweep_config['metric'] = metric

    parameters_dict = {  # This is to run a sweep. Random values from defined below will be evaluated.
        # All the parameters that are going to be evaluated
        'optimizer': {
            'value': 'adam'},
        'split': {
            'value': [0.7, 0.2, 0.1]},
        'epochs': {
            'value': 50},
        'classes': {
            'value': 3},
        'weight_decay': {
            'value': 1e-6},
        'learning_rate': {
            'values': [1e-3, 1e-4, 1e-5]},
        'batch_size': {
            'value': [64]},

        'hidden_layers': {
            'values':  [[64], [256, 128, 64], [256, 256, 256],[256, 128, 128, 128, 64], [1000, 500,  250, 100,  50]]},
        'AE_dropout': {
            'value': 0.4},
        'num_joint_masks': {
            'values': [0, 2, 4]},
        'timepoint_mask': {
            'values': [0, 0.2, 0.5, 0.75]},

        'z_size': {
            'values':  [10, 20, 32]},
        'B_value': {
            'value': 1},
        'CE_value': {
            'value': 1},
        'MSE_value': {
            'value': 1},

        'hidden_lstm_dim': {
            'values': [10, 20, 32]},
        'hidden_lstm_layers': {
            'values': [1, 2, 4]},
        'lstm_dropout': {
            'values': [0.1, 0.4]},
    }
    sweep_config['parameters'] = parameters_dict
    sweep_id = wandb.sweep(sweep_config, project=project_name)
    return wandb, sweep_id

def initialize_wandb_ConvVAE(project_name="Gait VAE", key='37592338ba8a67662e97a45da685a67744d7d823'):
    wandb.login(key=key)
    sweep_config = {
        'method': 'random'
    }
    metric = {
        'name': 'loss',
        'goal': 'minimize'
    }
    sweep_config['metric'] = metric

    parameters_dict = {  # This is to run a sweep. Random values from defined below will be evaluated.
        # All the parameters that are going to be evaluated
        'optimizer': {
            'value': 'adam'},
        'split': {
            'value': [0.7, 0.2, 0.1]},
        'epochs': {
            'value': 150},
        'classes': {
            'value': 3},
        'weight_decay': {
            'value': 1e-6},
        'learning_rate': {
            'values': [1e-3, 1e-4, 1e-5]},
        'batch_size': {
            'value': [64]},

        'hidden_layers': {
            'values':  [[256, 128, 64], [256, 256, 256],[256, 128, 128, 128, 64], [256, 128, 128, 64], [500, 450, 400, 350, 300, 250, 200, 150, 100, 75]]},
        'AE_dropout': {
            'values': [0.1, 0.4]},
        'num_joint_masks': {
            'values': [2, 8, 16]},
        'timepoint_mask': {
            'values': [0.1, 0.25, 0.5]},

        'z_size': {
            'values':  [10, 20, 32, 50]},
        'B_value': {
            'values': [1]},
        'CE_value': {
            'values': [1, 10]},
        'MSE_value': {
            'values': [1, 10, 100]},

        'hidden_lstm_dim': {
            'values': [10, 20, 32, 64]},
        'hidden_lstm_layers': {
            'values': [1, 2, 4]},
        'lstm_dropout': {
            'values': [0.1, 0.4]},

        'conv_kernels': {
            'values': [[3, 5, 7, 9], [3, 5, 7], [3, 5],
                       [3, 3, 3]]},
    }
    sweep_config['parameters'] = parameters_dict
    sweep_id = wandb.sweep(sweep_config, project=project_name)
    return wandb, sweep_id