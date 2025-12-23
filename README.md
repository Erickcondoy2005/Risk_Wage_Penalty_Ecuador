> **ACADEMIC DISCLOSURE:**
> Este repositorio contiene la replicación computacional y la extensión econométrica de mi investigación de pregrado realizada en la **Universidad Nacional de Loja (UNL)**, Facultad Jurídica, Social y Administrativa.
>
> El proyecto original, desarrollado en Stata, ha sido migrado exitosamente a una arquitectura **Python** para demostrar la robustez de los algoritmos de inferencia causal (Propensity Score Matching) y auditar la estabilidad de los estimadores frente a problemas de separación perfecta.
>
> **Autor:** Erick Condoy (Economista en Formación - UNL)
> **Stack:** Python 3.9 | Statsmodels | Sklearn | Pandas

---

# I. INTRODUCCIÓN

La seguridad ciudadana no es solo un imperativo social, sino una variable económica fundamental que condiciona la estructura del mercado laboral. En el caso de Ecuador, el rápido deterioro de las condiciones de seguridad pública durante el periodo 2023-2024 ha generado un choque exógeno sobre la fuerza de trabajo, obligando a un segmento significativo de la población económicamente activa a operar en entornos de alto riesgo (vía pública, transporte y comercio informal) sin protección institucional.

El problema central de esta investigación radica en determinar el mecanismo de transmisión de este shock de inseguridad sobre los salarios: ¿El mercado laboral ecuatoriano compensa la exposición al riesgo con mayores ingresos, o impone un castigo económico adicional?. La evidencia preliminar sugiere una distorsión severa: los datos de la ENEMDU 2024 revelan una brecha salarial bruta de **-$226.50 USD mensuales** en perjuicio de los trabajadores expuestos en comparación con aquellos que laboran en entornos protegidos (oficinas o locales cerrados). Esta diferencia, estadísticamente significativa, apunta *prima facie* hacia una penalización *ex ante*, desafiando la ortodoxia económica clásica.

El objetivo de este estudio es estimar el efecto causal de la exposición a la inseguridad sobre el ingreso laboral, aislando este impacto de otras covariables como el capital humano y la demografía mediante un diseño cuasi-experimental. Al cuantificar esta penalización, se busca aportar evidencia empírica sobre cómo la violencia actúa como un impuesto regresivo a la productividad individual.

# II. REVISIÓN DE LITERATURA: EL DILEMA TEÓRICO

La interpretación económica de la relación entre riesgo físico y salarios se debate entre dos enfoques teóricos contrapuestos que predicen signos opuestos para el coeficiente de impacto.

## 2.1. La Hipótesis de los Diferenciales Compensatorios (Prima de Riesgo)

Fundamentada en la teoría clásica de **Adam Smith** y formalizada posteriormente por **Sherwin Rosen (1974)**, este enfoque postula que los trabajos con características no pecuniarias negativas (como el riesgo físico, la insalubridad o la inseguridad) deben ofrecer salarios más altos para atraer oferta laboral.

Bajo esta lógica de equilibrio de mercado (*Market Clearing*), la "desutilidad" del riesgo debe ser compensada con una **Prima Salarial Positiva**.

* **Predicción Teórica:** $\beta_{riesgo} > 0$.
* **Mecanismo:** El trabajador racional exige un "sobreprecio" por exponer su integridad física; si el mercado funciona eficientemente, los salarios en el sector expuesto (calle) deberían ser sistemáticamente superiores a los del sector protegido, *ceteris paribus*.

## 2.2. La Teoría de la Segmentación y Precarización (Penalización)

En contraste, la literatura sobre mercados laborales segmentados y economía del desarrollo sugiere que, en contextos de alta informalidad y violencia sistémica, la inseguridad no genera una prima, sino que actúa como un costo de transacción o un "impuesto implícito".

Esta perspectiva sostiene que la exposición a la delincuencia:

1. **Reduce la Productividad Marginal:** El trabajador debe desviar tiempo y recursos para su autoprotección, reduciendo su eficiencia operativa.
2. **Destruye Capital Humano:** El estrés crónico y la interrupción de actividades limitan la acumulación de experiencia y habilidades.
3. **Actúa como Barrera de Entrada:** Los empleos de alta productividad huyen de las zonas inseguras ("Capital Flight"), dejando en el espacio público solo empleos de subsistencia con baja tecnología.

* **Predicción Teórica:** $\beta_{riesgo} < 0$.
* **Mecanismo:** La inseguridad fragmenta el mercado. Los trabajadores en zonas de riesgo no eligen libremente esa exposición por un mayor salario, sino que son empujados a ella por falta de oportunidades en el sector formal protegido. En este escenario, el riesgo es sinónimo de precariedad, resultando en una **Penalización Salarial** o castigo económico.

Este estudio contrastará empíricamente cuál de estas dos fuerzas domina en el Ecuador de 2024, utilizando métodos de inferencia causal para corregir el sesgo de selección observable.

# III. ESTRATEGIA DE IDENTIFICACIÓN ECONOMÉTRICA

Para estimar el impacto causal de la inseguridad en los ingresos y corregir el sesgo de autoselección por observables, se adopta un enfoque cuasi-experimental basado en el método de **Emparejamiento por Puntaje de Propensión (Propensity Score Matching - PSM)**, propuesto fundamentalmente por Rosenbaum y Rubin (1983).

El desafío econométrico reside en que la asignación de los trabajadores entre el sector "protegido" (oficina/local) y el sector "expuesto" (vía pública) no es aleatoria. Factores como la educación, la edad y el género influyen simultáneamente en la probabilidad de trabajar en la calle y en el nivel salarial, generando un sesgo de selección ($E[Y_{0i} | D_i=1] \neq E[Y_{0i} | D_i=0]$).

## 3.1. Modelo de Elección Binaria y Puntaje de Propensión

La estrategia se desarrolla en dos etapas secuenciales. En la primera, se estima la probabilidad condicional de que un individuo $i$ trabaje en una zona de riesgo ($D_i=1$) dado un vector de características observables $X_i$. Se utiliza un modelo **Probit** para modelar esta variable latente:

$$
p(X_i) = \Pr(D_i=1 | X_i) = \Phi(\beta_0 + \beta_1 X_i)
$$

Donde:

* $\Phi(\cdot)$: Función de distribución acumulada de la normal estándar.
* $X_i$: Vector de controles que incluye Capital Humano (Educación Superior), Demografía (Edad, Sexo, Estado Civil) y Geografía (Zona Urbana).

Este puntaje $p(X_i)$ reduce la multidimensionalidad de las covariables a un único escalar (*balancing score*), permitiendo comparar individuos con probabilidades idénticas de tratamiento.

## 3.2. Algoritmo de Emparejamiento y Estimador ATT

Una vez calculado el *propensity score*, se procede a estimar el **Efecto Promedio del Tratamiento en los Tratados (ATT)**. El estimador contrafactual compara el ingreso laboral observado ($Y_{1i}$) de los trabajadores expuestos con el ingreso imputado de sus "gemelos estadísticos" encontrados en el grupo de control ($Y_{0i}$):

$$
\tau_{ATT} = E[Y_{1i} | D_i=1, p(X_i)] - E[Y_{0i} | D_i=0, p(X_i)]
$$

Para la implementación computacional en **ECS QUANT**, se utilizó el algoritmo de **Vecino Más Cercano (Nearest Neighbor, $k=1$)** con las siguientes especificaciones robustas para garantizar convergencia:

1. **Métrica de Distancia:** *Linear Predictor* ($X\beta$) en lugar de probabilidad pura, para evitar compresión en los extremos.
2. **Tie-Breaking:** Aleatorización (*Shuffling*) del grupo de control antes del emparejamiento para eliminar sesgos de ordenamiento.
3. **Regularización:** Estimación mediante `LogisticRegression` con penalidad $L2$ (Ridge) para controlar la separación perfecta de variables.

---

# IV. DATOS Y VALIDACIÓN DE SUPUESTOS

## 4.1. Fuente de Información y Construcción de Variables

Se utilizan los microdatos de la **Encuesta Nacional de Empleo, Desempleo y Subempleo (ENEMDU Anual 2024)**. La muestra final depurada consta de **57,434 observaciones** tras aplicar filtros de población ocupada y edad activa (18-65 años).

### Tabla 1. Definición Operativa de Variables

| Variable                  | Mnemónico            | Descripción                                                                                                    | Rol en el Modelo             |
| :------------------------ | :-------------------- | :-------------------------------------------------------------------------------------------------------------- | :--------------------------- |
| **Ingreso Laboral** | `ln_wage`           | Logaritmo natural del ingreso mensual. Transformación necesaria para normalizar la distribución (Ver Fig. 1). | Variable Dependiente ($Y$) |
| **Inseguridad**     | `trabajo_expuesto`  | Dummy = 1 si trabaja en calle/ambulante/transporte; 0 si es oficina/local/fábrica.                             | Tratamiento ($D$)          |
| **Educación**      | `educ_sup`          | Dummy = 1 si posee título universitario o postgrado.                                                           | Control ($X$)              |
| **Mujer**           | `mujer`             | Dummy = 1 si es mujer. Captura brechas de género estructurales.                                                | Control ($X$)              |
| **Edad**            | `edad`, `edad_sq` | Edad en años y su término cuadrático para capturar rendimientos decrecientes de la experiencia.              | Control ($X$)              |

## 4.2. Validación del Supuesto de Soporte Común

La validez interna del PSM depende crucialmente de la existencia de una zona de **Soporte Común** (Common Support), que garantiza que para cada individuo tratado exista un contrafactual comparable en el grupo de control.

### Figura 1. Zona de Soporte Común (Densidad Kernel)

![Distribución de Soporte Común](Fig3_Common_Support.png)

**Interpretación Técnica:**
El gráfico de densidad (Kernel Density Plot) demuestra un solapamiento sustancial entre las distribuciones del *propensity score* del grupo de control (Azul/Navy) y el de tratamiento (Rojo/Maroon).

* Aunque el grupo expuesto tiende a tener probabilidades más altas (sesgo a la derecha), existe suficiente masa probabilística del grupo de control en todo el espectro (0 a 1).
* Esto confirma que el algoritmo logró encontrar exitosamente "gemelos estadísticos" para los trabajadores expuestos, validando la comparabilidad de los grupos sin necesidad de extrapolaciones forzadas.

## 4.3. Estadísticos Descriptivos y Brecha "Naive"

Antes de cualquier corrección econométrica, los datos revelan una disparidad estructural severa.

### Tabla 2. Brecha Salarial Bruta (Diferencia de Medias)

| Grupo                            | Observaciones | Ingreso Medio ($)   | Desv. Estándar |
| :------------------------------- | :------------ | :------------------ | :-------------- |
| **Protegido (Control)**    | 53,261        | $940.62             | 711.42          |
| **Expuesto (Tratamiento)** | 4,173         | $714.12             | 422.28          |
| **Diferencia (Brecha)**    | -             | **-$226.50*** | -               |

*Fuente: Cálculos propios (Python Pandas). Diferencia significativa al 1%.*

Esta brecha bruta de **$226.50 USD** sugiere una penalización inicial, pero está contaminada por diferencias en capital humano (el grupo expuesto tiene significativamente menos educación superior). La sección de resultados aislará el efecto puro de la inseguridad descontando estos factores.

# V. DISCUSIÓN DE RESULTADOS EMPÍRICOS

La modelización econométrica se ejecutó en tres fases progresivas para descomponer la brecha salarial: (1) Estimación Naive, (2) Ajuste por Observables Lineales y (3) Estimación Causal Robusta.

## 5.1. La Jerarquía del Impacto: De la Correlación a la Causalidad

La **Tabla 3** resume los coeficientes estimados bajo las distintas especificaciones. Se observa una consistencia notable en el signo negativo a través de todos los modelos, lo que confiere robustez al hallazgo de penalización.

### Tabla 3. Efecto de la Exposición a la Inseguridad en el Ingreso Laboral

*Variable Dependiente: Logaritmo del Ingreso Laboral (`ln_wage`)*

| Especificación del Modelo   | Estimador           | Coeficiente ($\beta / \tau$) | Error Estándar | Efecto % Aprox. | Interpretación Técnica                                                               |
| :--------------------------- | :------------------ | :----------------------------: | :-------------: | :--------------: | :------------------------------------------------------------------------------------- |
| **(1) OLS Naive**      | Mínimos Cuadrados  |       **-0.2066***       |     0.0079     | **-20.7%** | Brecha bruta sin controles. Sobreestima el impacto al capturar diferencias educativas. |
| **(2) OLS Controlado** | Mínimos Cuadrados  |       **-0.1411***       |     0.0074     | **-14.1%** | Brecha ajustada por Capital Humano y Demografía (Aproximación lineal).               |
| **(3) PSM Robust**     | ATT (Sklearn Ridge) |       **-0.1606***       |     0.0082     | **-16.1%** | **Efecto Causal Neto.** Comparación contrafactual estricta (Non-parametric).    |

*Nota: *** Significancia al 1% (p < 0.01). El efecto porcentual exacto para coeficientes grandes se calcula como $e^\beta - 1$.*

## 5.2. Interpretación Económica y Convergencia

El hallazgo central del estudio reside en el coeficiente del **Modelo (3)**: $\tau_{ATT} = -0.1606$.
Esto implica que, al comparar dos individuos idénticos en educación, edad, género y ubicación, aquel que es "empujado" a trabajar en condiciones de inseguridad (calle/transporte) percibe, en promedio, un **16.1% menos de ingresos** que su contraparte protegida.

**Análisis de la Discrepancia OLS vs. PSM:**
Es relevante notar que el estimador causal (-16.1%) es mayor que el estimador OLS controlado (-14.1%).

* Esto sugiere que el modelo lineal tradicional (OLS) subestima ligeramente la penalización real.
* El PSM, al restringir la comparación a la zona de *Soporte Común* y ponderar por la probabilidad de tratamiento, captura mejor la dinámica de los trabajadores marginales que están en la frontera entre la formalidad y la calle, revelando que el castigo del mercado es más severo de lo que sugiere una regresión lineal simple.

---

# VI. CONCLUSIONES E IMPLICACIONES DE POLÍTICA

La evidencia empírica robusta generada a través de la infraestructura **ECS QUANT** permite derivar tres conclusiones fundamentales para la política económica del Ecuador en 2024.

## 6.1. Refutación de la Hipótesis de Rosen (No hay Prima de Riesgo)

Los datos rechazan contundentemente la *Teoría de los Diferenciales Compensatorios* para el caso ecuatoriano. El mercado laboral no está compensando el riesgo físico asumido por los trabajadores en la vía pública. Por el contrario, la correlación negativa y causal demuestra que la inseguridad actúa como un desamenidad pura que no genera retorno alguno.

## 6.2. La Inseguridad como Impuesto Regresivo

El coeficiente de **-16.06%** debe interpretarse como un "impuesto implícito" a la productividad. La violencia y la falta de protección estatal no solo afectan el bienestar físico, sino que deprimen activamente la capacidad de generación de ingresos de los hogares.

* Al actuar como un costo de transacción que fragmenta el mercado, la inseguridad empuja a los trabajadores hacia equilibrios de baja productividad (trampa de pobreza).
* Este "impuesto" es regresivo, pues afecta desproporcionadamente a trabajadores con menor acumulación de capital humano que no pueden acceder a entornos protegidos (oficinas).

## 6.3. Implicación de Política: Seguridad es Reactivación

Bajo la óptica de la *Teoría de la Segmentación*, se concluye que las políticas de seguridad ciudadana no deben verse como gastos aislados de orden público, sino como **políticas de oferta laboral**.

* Recuperar el espacio público no solo reduce la victimización, sino que elimina la penalización del 16% sobre los ingresos, actuando como un shock positivo de productividad agregada.
* **Recomendación:** La inversión en infraestructura de seguridad en zonas comerciales populares tendría una tasa de retorno económica directa al cerrar esta brecha salarial injustificada.

---

# VII. LIMITACIONES Y VALIDACIÓN TÉCNICA

Este estudio se adhiere a los estándares de transparencia científica, reconociendo las siguientes limitaciones inherentes al diseño observacional:

1. **Selección sobre No Observables:** Aunque el PSM corrige rigurosamente por observables (educación, edad), no puede controlar factores no medibles como la "aversión al riesgo" innata o la "habilidad blanda". Si los trabajadores más hábiles evitan sistemáticamente la calle por razones no capturadas en la encuesta, el estimador podría tener un sesgo remanente.
2. **Naturaleza Transversal:** Al utilizar datos de corte transversal (ENEMDU 2024), se estima un efecto estático. No es posible observar la dinámica temporal de cómo un mismo individuo ve afectado su salario al transitar de un sector protegido a uno expuesto (falta de datos de panel).

1. **Setup:** - Clonar el repositorio.
   - Descargar la base `enemdu_personas_2024_anual.sav` desde el [INEC Ecuador](https://www.ecuadorencifras.gob.ec).
   - Colocar el archivo en la carpeta local: `01_Data/Raw/PJ_Risk_Wage_Penalty`.
