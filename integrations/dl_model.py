import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class AdvancedNN(keras.Model):
    """Red neuronal profunda optimizada para Average Precision >= 80% en clasificación de marketing."""

    def __init__(self, input_dim: int, dropout_rate: float = 0.3, l2_reg: float = 0.0001):
        super(AdvancedNN, self).__init__()
        self.input_dim = input_dim
        self.dropout_rate = dropout_rate
        self.l2_reg = l2_reg

        # Capas
        self.dense1 = layers.Dense(256, activation=None, kernel_regularizer=keras.regularizers.l2(l2_reg))
        self.bn1 = layers.BatchNormalization()
        self.act1 = layers.Activation('relu')
        self.dropout1 = layers.Dropout(dropout_rate)

        self.dense2 = layers.Dense(128, activation=None, kernel_regularizer=keras.regularizers.l2(l2_reg))
        self.bn2 = layers.BatchNormalization()
        self.act2 = layers.Activation('relu')
        self.dropout2 = layers.Dropout(dropout_rate)

        self.dense3 = layers.Dense(64, activation=None, kernel_regularizer=keras.regularizers.l2(l2_reg))
        self.bn3 = layers.BatchNormalization()
        self.act3 = layers.Activation('relu')
        self.dropout3 = layers.Dropout(dropout_rate * 0.8)

        self.dense4 = layers.Dense(32, activation=None, kernel_regularizer=keras.regularizers.l2(l2_reg))
        self.bn4 = layers.BatchNormalization()
        self.act4 = layers.Activation('relu')
        self.dropout4 = layers.Dropout(dropout_rate * 0.6)

        self.dense5 = layers.Dense(16, activation=None, kernel_regularizer=keras.regularizers.l2(l2_reg))
        self.bn5 = layers.BatchNormalization()
        self.act5 = layers.Activation('relu')

        # Capa de salida (logits)
        self.output_layer = layers.Dense(1, activation=None)

    def call(self, inputs, training=None):
        x = self.dense1(inputs)
        x = self.bn1(x, training=training)
        x = self.act1(x)
        x = self.dropout1(x, training=training)

        x = self.dense2(x)
        x = self.bn2(x, training=training)
        x = self.act2(x)
        x = self.dropout2(x, training=training)

        x = self.dense3(x)
        x = self.bn3(x, training=training)
        x = self.act3(x)
        x = self.dropout3(x, training=training)

        x = self.dense4(x)
        x = self.bn4(x, training=training)
        x = self.act4(x)
        x = self.dropout4(x, training=training)

        x = self.dense5(x)
        x = self.bn5(x, training=training)
        x = self.act5(x)

        logits = self.output_layer(x)
        return logits


class SimpleNN(keras.Model):
    """Modelo simple para compatibilidad (fallback)."""

    def __init__(self, input_dim: int):
        super(SimpleNN, self).__init__()
        self.dense1 = layers.Dense(64, activation='relu')
        self.dropout1 = layers.Dropout(0.3)
        self.dense2 = layers.Dense(32, activation='relu')
        self.dropout2 = layers.Dropout(0.3)
        self.output_layer = layers.Dense(1, activation=None)

    def call(self, inputs, training=None):
        x = self.dense1(inputs)
        x = self.dropout1(x, training=training)
        x = self.dense2(x)
        x = self.dropout2(x, training=training)
        logits = self.output_layer(x)
        return logits
