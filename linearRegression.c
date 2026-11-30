#include "types.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define MAX_ROWS 20640
#define MAX_CHAR 1000
#define N_FEAT 8

typedef struct Mat {
  i32 rows, cols;
  f64 *data;
} Mat;

Mat mat_create(i32 rows, i32 cols) {
  Mat m = {rows, cols, malloc(sizeof(f64) * rows * cols)};
  if (m.data == NULL) {
    perror("malloc");
    exit(1);
  }
  return m;
}

void mat_free(Mat *m) {
  free(m->data);
  m->data = NULL;
}

void shuffle(i32 *idx, i32 n) {
  for (i32 i = n - 1; i > 0; i--) {
    i32 j = rand() % (i + 1);
    i32 tmp = idx[i];
    idx[i] = idx[j];
    idx[j] = tmp;
  }
}

// copia la riga src_row di src nella riga dst_row di dst
void copy_row(Mat *dst, i32 dst_row, const Mat *src, i32 src_row) {
  for (i32 j = 0; j < src->cols; j++)
    dst->data[dst_row * dst->cols + j] = src->data[src_row * src->cols + j];
}

// calcola media e deviazione standard di ogni colonna di X
void compute_stats(const Mat *X, f64 *mean, f64 *std) {
  for (i32 j = 0; j < X->cols; j++) {
    f64 sum = 0.0;
    for (i32 i = 0; i < X->rows; i++)
      sum += X->data[i * X->cols + j];
    mean[j] = sum / X->rows;

    f64 sq = 0.0;
    for (i32 i = 0; i < X->rows; i++) {
      f64 d = X->data[i * X->cols + j] - mean[j];
      sq += d * d;
    }
    std[j] = sqrt(sq / X->rows);
    if (std[j] == 0.0)
      std[j] = 1.0; // evita la divisione per 0
  }
}

// applica (x - mean) / std a ogni colonna
void standardize(Mat *X, const f64 *mean, const f64 *std) {
  for (i32 i = 0; i < X->rows; i++)
    for (i32 j = 0; j < X->cols; j++)
      X->data[i * X->cols + j] = (X->data[i * X->cols + j] - mean[j]) / std[j];
}

// nuova matrice con una colonna di 1 in testa (bias)
Mat add_bias(const Mat *X) {
  Mat B = mat_create(X->rows, X->cols + 1);
  for (i32 i = 0; i < X->rows; i++) {
    B.data[i * B.cols] = 1.0;
    for (i32 j = 0; j < X->cols; j++)
      B.data[i * B.cols + j + 1] = X->data[i * X->cols + j];
  }
  return B;
}

// previsione per una riga: w · x
f64 predict_row(const Mat *X, i32 i, const f64 *w) {
  f64 p = 0.0;
  for (i32 j = 0; j < X->cols; j++)
    p += X->data[i * X->cols + j] * w[j];
  return p;
}

// MSE = media degli errori al quadrato
f64 mse(const Mat *X, const Mat *y, const f64 *w) {
  f64 loss = 0.0;
  for (i32 i = 0; i < X->rows; i++) {
    f64 e = predict_row(X, i, w) - y->data[i];
    loss += e * e;
  }
  return loss / X->rows;
}

// gradient descent: gira le "manopole" w finché la loss scende
void train_gd(const Mat *X, const Mat *y, f64 *w, f64 lr, i32 epochs) {
  i32 n = X->rows, d = X->cols;
  f64 *grad = malloc(sizeof(f64) * d);
  if (grad == NULL) {
    perror("malloc");
    exit(1);
  }

  for (i32 j = 0; j < d; j++)
    w[j] = 0.0;

  for (i32 ep = 0; ep < epochs; ep++) {
    for (i32 j = 0; j < d; j++)
      grad[j] = 0.0;

    for (i32 i = 0; i < n; i++) {
      f64 e = predict_row(X, i, w) - y->data[i]; // errore su questa riga
      for (i32 j = 0; j < d; j++)
        grad[j] += e * X->data[i * d + j]; // somma errore * feature
    }
    for (i32 j = 0; j < d; j++)
      w[j] -= lr * (2.0 / n) * grad[j]; // passo in discesa

    if (ep % 500 == 0)
      printf("epoch %4d  loss %f\n", ep, mse(X, y, w));
  }
  free(grad);
}

// R² = 1 - SS_res / SS_tot
f64 r2(const Mat *X, const Mat *y, const f64 *w) {
  f64 mean = 0.0;
  for (i32 i = 0; i < y->rows; i++)
    mean += y->data[i];
  mean /= y->rows;

  f64 ss_res = 0.0, ss_tot = 0.0;
  for (i32 i = 0; i < y->rows; i++) {
    f64 e = predict_row(X, i, w) - y->data[i];
    f64 t = y->data[i] - mean;
    ss_res += e * e;
    ss_tot += t * t;
  }
  return 1.0 - ss_res / ss_tot;
}

int main(void) {
  // 1. caricamento dati
  FILE *f = fopen("cal_housing.data", "r");
  if (f == NULL) {
    perror("Error opening cal_housing.data");
    return 1;
  }

  Mat X = mat_create(MAX_ROWS, N_FEAT);
  Mat y = mat_create(MAX_ROWS, 1);

  char row[MAX_CHAR];
  i32 i = 0;
  while (fgets(row, MAX_CHAR, f) != NULL && i < MAX_ROWS) {
    f64 v[9];
    i32 parsed = sscanf(row, "%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf", &v[0],
                        &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7], &v[8]);
    if (parsed != 9)
      continue;

    for (i32 j = 0; j < N_FEAT; j++)
      X.data[i * X.cols + j] = v[j];
    y.data[i] = v[8];
    i++;
  }
  fclose(f);
  X.rows = y.rows = i; // righe effettivamente lette

  // 2. shuffle + split 80/20
  srand(42); // seed fisso, così i risultati sono riproducibili
  i32 n = X.rows;
  i32 *idx = malloc(sizeof(i32) * n);
  if (idx == NULL) {
    perror("malloc");
    return 1;
  }
  for (i32 k = 0; k < n; k++)
    idx[k] = k;
  shuffle(idx, n);

  i32 n_train = (i32)(n * 0.8);
  i32 n_test = n - n_train;

  Mat X_train = mat_create(n_train, X.cols), y_train = mat_create(n_train, 1);
  Mat X_test = mat_create(n_test, X.cols), y_test = mat_create(n_test, 1);

  for (i32 k = 0; k < n_train; k++) {
    copy_row(&X_train, k, &X, idx[k]);
    copy_row(&y_train, k, &y, idx[k]);
  }
  for (i32 k = 0; k < n_test; k++) {
    copy_row(&X_test, k, &X, idx[n_train + k]);
    copy_row(&y_test, k, &y, idx[n_train + k]);
  }
  printf("train: %d  test: %d\n", n_train, n_test);

  // 3. standardizzazione (mean e std solo dal train) + scala di y
  f64 mean[N_FEAT], std[N_FEAT];
  compute_stats(&X_train, mean, std);
  standardize(&X_train, mean, std);
  standardize(&X_test, mean, std);

  for (i32 k = 0; k < y_train.rows; k++)
    y_train.data[k] /= 100000.0;
  for (i32 k = 0; k < y_test.rows; k++)
    y_test.data[k] /= 100000.0;

  // 4. colonna di 1
  Mat Xb_train = add_bias(&X_train); // 16512 x 9
  Mat Xb_test = add_bias(&X_test);   // 4128 x 9

  // 5. training
  f64 w[N_FEAT + 1];
  train_gd(&Xb_train, &y_train, w, 0.1, 3000);

  // 6. valutazione
  printf("\nTrain RMSE: %.0f $   R2: %.3f\n",
         sqrt(mse(&Xb_train, &y_train, w)) * 100000,
         r2(&Xb_train, &y_train, w));
  printf("Test  RMSE: %.0f $   R2: %.3f\n",
         sqrt(mse(&Xb_test, &y_test, w)) * 100000, r2(&Xb_test, &y_test, w));

  const char *names[N_FEAT + 1] = {"bias",       "longitude",  "latitude",
                                   "housingAge", "totalRooms", "totalBedrooms",
                                   "population", "households", "medianIncome"};
  printf("\nWeights:\n");
  for (i32 j = 0; j < N_FEAT + 1; j++)
    printf("w[%d] %-14s = %f\n", j, names[j], w[j]);

  // pulizia
  mat_free(&X);
  mat_free(&y);
  mat_free(&X_train);
  mat_free(&y_train);
  mat_free(&X_test);
  mat_free(&y_test);
  mat_free(&Xb_train);
  mat_free(&Xb_test);
  free(idx);
  return 0;
}
