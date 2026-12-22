---
titolo_ricerca: "Classifier-free guidance e le altre guide della diffusione"
descrizione: "Come si orienta un modello di diffusione: la guida letta con la
  regola di Bayes, che cosa fa alla distribuzione e le guide che non chiedono di
  riaddestrare."
---
# Piegare la generazione: guida, vincoli, preferenze

Nel 2021 Prafulla Dhariwal e Alex Nichol {cite}`dhariwal2021diffusion`
mostrano che un modello di diffusione può superare le GAN, e ci riescono con
due accorgimenti, che contano in misura diversa a seconda del compito. Il primo
è un'architettura migliore, che da sola basta quando si genera senza indicare
che cosa generare. Il secondo serve quando si chiede un'immagine di una
categoria precisa, e a prima vista sembra un espediente. Si addestra un
classificatore a riconoscere le categorie su immagini rumorose; durante la
generazione, poi, a ogni passo si sposta l'immagine nella direzione in cui
cresce la probabilità che il classificatore assegna alla categoria richiesta. Su
ImageNet $256\times256$ l'architettura da sola arriva a un FID di $10{,}94$,
peggiore dei $6{,}95$ di BigGAN-deep, la migliore GAN di allora; con il
classificatore il FID scende a $4{,}59$.

L'espediente discende in realtà da una sola riga del teorema di Bayes, e quella
riga accomuna tutti i modi di indicare a un modello che cosa generare: fargli
seguire un testo, imporgli un vincolo che non ha mai incontrato, orientarlo
verso le preferenze delle persone. La stessa riga permette anche di capire che
cosa queste tecniche fanno alla distribuzione dei risultati, e l'effetto è più
forte di quanto si racconti di solito.

## Una riga di Bayes, e tutte le guide

`````{tab} Elementare

Il modello di diffusione sa fare una cosa sola: in ogni punto del percorso
indica in quale direzione muoversi per rendere l'immagine più credibile.
Possiamo chiamarla la bussola della credibilità (la credibilità di un'immagine
ha un nome tecnico, verosimiglianza). Per ottenere ciò che si è chiesto manca
una seconda bussola, che indichi la direzione verso la richiesta.

Le due bussole si combinano con il calcolo che si fa ogni volta che un indizio
nuovo ci fa cambiare opinione, e quel calcolo sta in una riga. La direzione
verso «immagini credibili che contengono un gatto» è la somma di due
direzioni: quella verso «immagini credibili» e quella verso «cose che a un
riconoscitore di gatti sembrano gatti». [Le due bussole si sommano, e la loro
somma indica la strada]{.pt-matita}.

Da questa riga nascono due metodi. Il primo, quello del 2021, ricava la seconda
bussola da un riconoscitore addestrato a parte (il termine tecnico è
classificatore): si guarda quanto il riconoscitore è convinto di vedere un
gatto, si calcola in quale direzione ritoccare i pixel per convincerlo di più,
e si somma questa direzione a quella della prima bussola. Il metodo funziona,
ma impone due requisiti: bisogna disporre di un riconoscitore, e bisogna averlo
addestrato su immagini rumorose, perché è su quelle che verrà interrogato. Un
riconoscitore normale, davanti a un'immagine mezza distrutta dal rumore,
risponde a caso.

Il secondo metodo, quello che si usa oggi, nasce dall'osservazione che il
riconoscitore non è necessario. Si interroga la stessa rete due volte, una con
la richiesta e una senza, e la differenza fra le due risposte fornisce la
seconda bussola, senza bisogno di nessun altro componente. La {doc}`sezione su
Stable Diffusion </ModelliDiffusione/stable-diffusion>` descrive questo metodo
per esteso, compreso il motivo per cui il classificatore si può eliminare.

Resta però un punto da chiarire: la riga di Bayes giustifica la somma delle due
bussole così come sono, mentre nella pratica la seconda si moltiplica per
sette, o per dieci. Quel numero si chiama **peso della guida**: il calcolo di
Bayes non lo prevede, ed è stato aggiunto perché funziona. Il suo effetto sulla
distribuzione dei risultati, comunque, si può misurare.

`````

`````{tab} Superiore

Consideriamo il teorema di Bayes, $p(\mathbf{x}\mid c)\propto
p(\mathbf{x})\,p(c\mid \mathbf{x})$. Se si prende il gradiente del logaritmo
rispetto a $\mathbf{x}$, la costante di normalizzazione sparisce, e si ottiene

$$
\nabla_{\mathbf{x}}\log p_t(\mathbf{x}\mid c)
= \nabla_{\mathbf{x}}\log p_t(\mathbf{x})
+ \nabla_{\mathbf{x}}\log p_t(c\mid\mathbf{x}) .
$$

Il primo termine è il punteggio che il modello ha già appreso; il secondo è
l'unico contributo del condizionamento. Di conseguenza [tutte le tecniche di
guida sono modi diversi di ottenere quel secondo termine]{.pt-matita}.

**Classifier guidance** {cite}`dhariwal2021diffusion`. Si addestra un
classificatore $p_\psi(c\mid
\mathbf{x}_t, t)$ sui dati rumorosi, a tutti i livelli di rumore, e si
definisce la predizione guidata

$$
\tilde{\boldsymbol{\epsilon}} = \boldsymbol{\epsilon}_\theta
- s\,\sigma_t\,\nabla_{\mathbf{x}}\log p_\psi(c\mid\mathbf{x}_t,t),
$$

dove $s$ è il peso della guida e il fattore $\sigma_t$ converte il punteggio
nella predizione del rumore. L'addestramento sui dati rumorosi è il limite
pratico del metodo, ed è richiesto perché un classificatore ordinario, davanti
a un ingresso rumoroso, cioè fuori dalla distribuzione su cui è stato
addestrato, ha gradienti privi di significato.

**Classifier-free guidance** {cite}`ho2022classifier`. La stessa riga di
Bayes, letta al contrario, dà
$\nabla\log p_t(c\mid\mathbf{x}) = \nabla\log p_t(\mathbf{x}\mid c) -
\nabla\log p_t(\mathbf{x})$: il termine che manca è la differenza fra la
predizione condizionata e quella non condizionata, e le due predizioni si
ottengono dalla stessa rete. Si arriva così a

$$
\tilde{\boldsymbol{\epsilon}} = \boldsymbol{\epsilon}_\theta(\mathbf{x}_t,
\varnothing) + w\big(\boldsymbol{\epsilon}_\theta(\mathbf{x}_t,c)
- \boldsymbol{\epsilon}_\theta(\mathbf{x}_t,\varnothing)\big) .
$$

Adottiamo la convenzione in cui $w = 1$ dà la condizionata; Ho e Salimans
scrivono invece $(1+w)\,\boldsymbol{\epsilon}_\theta(\mathbf{x}_t,c) -
w\,\boldsymbol{\epsilon}_\theta(\mathbf{x}_t,\varnothing)$, e il loro $w$
corrisponde al nostro meno uno. Riscritta sui punteggi, la combinazione è
$(1-w)\,\mathbf{s}_\varnothing +
w\,\mathbf{s}_c$, cioè il punteggio formale di $p(\mathbf{x}\mid
c)^w\,p(\mathbf{x})^{1-w} \propto p(\mathbf{x})\,p(c\mid\mathbf{x})^w$. Per
$w > 1$ l'esponente della distribuzione non condizionata è negativo, e si parla
per questo di **estrapolazione**. Ogni passo guidato richiede due valutazioni
della rete. Per tornare a una sola, la guida si può distillare nel modello: si
addestra una rete che riceve $w$ come ingresso e restituisce la predizione
guidata in una sola valutazione {cite}`meng2023distillation`. È la strada
seguita dai generatori a pochi passi.

**Osservazione.** Per $w=1$ la predizione guidata coincide con
$\boldsymbol{\epsilon}_\theta(\mathbf{x}_t,c)$, cioè con il campionamento dalla
condizionata vera, e la formula di Bayes è rispettata. Per $w>1$ non lo è più:
si estrapola oltre il punto che il teorema autorizza. L'errore da evitare è
l'interpretazione diffusa secondo cui il risultato equivalga a campionare dalla
distribuzione inclinata

$$
q_w(\mathbf{x}) \;\propto\; p(\mathbf{x})\,p(c\mid\mathbf{x})^{w},
$$

lettura che sarebbe corretta se la guida si applicasse una volta sola, alla
distribuzione finale. Applicata invece a ogni istante lungo la traiettoria, la
guida non produce quella distribuzione, perché la composizione di punteggi
inclinati a tempi diversi non è il punteggio dell'inclinata al tempo finale
{cite}`du2023reduce`. Bradley e Nakkiran {cite}`bradley2024classifier` lo
dimostrano per due campionatori molto usati, DDPM e DDIM, e la differenza si
può misurare.

`````

## Che cosa la guida fa davvero alla distribuzione

Per misurare l'effetto della guida usiamo il banco di prova della
{doc}`sezione sul limite continuo </ModelliDiffusione/sde-e-ode>`, con una
modifica: ogni classe è una gaussiana di deviazione standard $0{,}5$ attorno al
proprio centro, che vale $-1{,}5$ o $+1{,}5$. In questo modo si può misurare
anche di quanto la guida restringe la distribuzione. Il punteggio condizionato
e quello libero, cioè il punteggio della miscela delle due classi, hanno forma
chiusa: i due punteggi che si sommano sono esatti, e quello che si misura è
l'effetto della guida, non gli errori di una rete.

```python
import numpy as np

MU, S, T_MIN = np.array([-1.5, 1.5]), 0.5, 1e-3
B_MIN, B_MAX = 0.1, 20.0
beta = lambda t: B_MIN + t * (B_MAX - B_MIN)
alpha = lambda t: np.exp(-0.5 * (B_MIN * t + 0.5 * (B_MAX - B_MIN) * t**2))

def score_condizionato(x, t, k):
    """Con la classe nota i dati sono una gaussiana sola: punteggio esatto."""
    a = alpha(t)
    v = a * a * S * S + (1 - a * a)
    return -(x - a * MU[k]) / v

def score_libero(x, t):
    a = alpha(t)
    v = a * a * S * S + (1 - a * a)
    d = x[:, None] - a * MU[None, :]
    w = np.exp(-0.5 * d * d / v)
    w /= w.sum(axis=1, keepdims=True)
    return -(w * d).sum(axis=1) / v

def genera(forza, n=20000, passi=400):
    rng = np.random.default_rng(0)
    x = rng.normal(size=n)
    ts = np.linspace(1.0, T_MIN, passi + 1)
    for i in range(passi):
        t, dt = ts[i], ts[i + 1] - ts[i]
        libero = score_libero(x, t)
        guidato = libero + forza * (score_condizionato(x, t, 1) - libero)
        x = x + dt * (-0.5 * beta(t) * x - 0.5 * beta(t) * guidato)
    return x

# la distribuzione che la lettura corrente attribuisce alla guida
xg = np.linspace(-8, 8, 400_001)
gauss = lambda m: np.exp(-0.5 * ((xg - m) / S)**2)
p = 0.5 * gauss(MU[0]) + 0.5 * gauss(MU[1])
p_classe = gauss(MU[1]) / (gauss(MU[0]) + gauss(MU[1]))

print("forza |  campionatore vero  |  p(x) p(c|x)^w")
for forza in (1.0, 3.0, 7.5):
    x = genera(forza)
    q = p * p_classe**forza
    q /= np.trapezoid(q, xg)
    m = np.trapezoid(xg * q, xg)
    s = np.sqrt(np.trapezoid((xg - m)**2 * q, xg))
    print(f"{forza:5.1f} |  {x.mean():+.3f}  {x.std():.3f}      |  "
          f"{m:+.3f}  {s:.3f}")
# -> forza |  campionatore vero  |  p(x) p(c|x)^w
# ->   1.0 |  +1.499  0.498      |  +1.500  0.500
# ->   3.0 |  +2.019  0.311      |  +1.505  0.494
# ->   7.5 |  +2.570  0.247      |  +1.508  0.490
```

`````{tab} Elementare

Per la classe scelta, i dati veri hanno centro in $1{,}5$ e larghezza
$0{,}5$. Con il peso della guida pari a uno il campionatore ritrova proprio
questi valori, $1{,}499$ e $0{,}498$, e i millesimi che mancano sono dovuti
soprattutto al numero finito di campioni. Questo accordo è la prova che il
calcolo è corretto.

Circola poi una formula che dice di quanto la guida dovrebbe spostare la
distribuzione. Applicata a questo caso, la formula prevede che, alzando il peso
fino a sette e mezzo, il centro si sposti di otto millesimi e la larghezza
diminuisca di un centesimo, cioè quasi niente.

Il campionatore, invece, fa due cose insieme. Anzitutto restringe la
distribuzione: la larghezza scende da $0{,}5$ a $0{,}31$ con il peso a tre, e a
$0{,}25$ con il peso a sette e mezzo, cioè si dimezza. Inoltre la sposta: il
centro passa da $1{,}5$ a $2{,}02$ e poi a $2{,}57$, un valore che cade nella
coda della distribuzione vera, in una zona dove si trovava un esempio su
sessanta.

Il secondo effetto, lo spostamento, è quello che nelle immagini si vede di più:
colori più saturi del vero e contrasti più duri. Nel banco di prova i numeri
prendono il posto dei pixel, e uscire dalla zona dei dati corrisponde a usare
colori più accesi di quelli che si trovano nelle foto vere. Il primo effetto,
il restringimento, toglie invece varietà e rende le composizioni tutte uguali;
insieme, i due prendono il nome di «sovracottura». Con il peso a sette e mezzo,
che è il valore predefinito di Stable Diffusion, i campioni non provengono
dalla distribuzione dei dati con quell'etichetta: [provengono da una
distribuzione larga la metà e centrata un'unità più in là]{.pt-matita}.

I rimedi in uso nascono tutti da questa diagnosi. Si può riscalare la spinta
guidata, riportandone l'ampiezza a quella della sola bussola condizionata:
l'esagerazione si attenua e la direzione non cambia. In pratica la spinta
riscalata si mescola poi con quella di partenza, perché il solo riscalamento
produce immagini spente. Si possono anche tagliare a ogni passo i valori
estremi, non a una soglia fissa ma a un livello calcolato di volta in volta in
base ai valori dell'immagine. Infine si può accendere la guida soltanto in un
tratto del percorso. Quest'ultimo rimedio non aggiunge calcolo, perché fuori
dal tratto basta interrogare la rete una volta sola; per scegliere il tratto,
però, bisogna sapere dove nasce il danno.

La guida, comunque, non è un difetto da eliminare. Senza di essa, i generatori
che disegnano a partire da una descrizione la seguono così poco da risultare
inutilizzabili: nell'immagine compare il gatto, ma non lo stile ad acquerello.
Per questo l'effetto misurato sul banco di prova si accetta di proposito.

`````

`````{tab} Superiore

Nel confronto, la prima delle due colonne di risultati riporta media e
deviazione standard dei campioni prodotti dal campionatore vero; la seconda le
stesse grandezze per la distribuzione inclinata $q_w \propto p\,p(c\mid
\cdot)^w$, calcolate per quadratura su una griglia fitta.

Per $w=1$ le due colonne coincidono, come devono, perché con peso unitario la
guida equivale al campionamento dalla condizionata.

Per $w>1$ le due colonne divergono nettamente. A $w=7{,}5$, ad esempio, il
campionatore produce media $2{,}57$ e deviazione standard $0{,}247$, mentre la
distribuzione inclinata ha media $1{,}508$ e deviazione standard $0{,}490$.
Rispetto ai dati veri, la media del campionatore è spostata di più di due
deviazioni standard, e la larghezza è dimezzata. [La guida applicata lungo la
traiettoria non campiona dalla distribuzione inclinata]{.pt-matita}, e la
formula che si cita per giustificarla descrive un oggetto diverso da quello che
si ottiene.

La ragione è che inclinazione e diffusione sono operazioni che non commutano.
Il punteggio inclinato al tempo $t$,
$\nabla\log p_t + w\nabla\log p_t(c\mid\cdot)$, non coincide con il punteggio
al tempo $t$ della distribuzione che si otterrebbe diffondendo $q_w$, e
l'errore si accumula a ogni passo. Sul banco di prova, con due classi
simmetriche e gaussiane, l'effetto è una deriva verso l'esterno, cioè lontano
dall'altra classe; in generale, la direzione della deriva dipende dalla
geometria delle classi.

Le mitigazioni in uso derivano tutte da questa diagnosi:

- **CFG rescale** {cite}`lin2024common`: la deviazione standard della
  predizione guidata si riporta a quella della predizione condizionata (non a
  quella della non condizionata), e il risultato si mescola con la predizione
  guidata secondo un peso $\phi$, perché il solo riscalamento produce immagini
  spente. Il metodo corregge la deriva di scala senza modificare la direzione.
- **Dynamic thresholding** {cite}`saharia2022photorealistic`: a ogni passo si
  satura $\hat{\mathbf{x}}_0$ a un quantile alto dei suoi valori assoluti,
  invece che a una soglia fissa, e poi lo si riscala. Il metodo corregge
  l'uscita dei valori dall'intervallo dei dati.
- **Intervallo di guida** {cite}`kynkaanniemi2024guidance`: la guida si applica
  solo per $t$ in una fascia, e agli estremi si lascia $w=1$. Le due ragioni
  per spegnerla agli estremi non sono simmetriche. Ad alto rumore la guida
  amplifica una differenza fra le due predizioni che nei modelli veri resta
  grande, e fa danno; a basso rumore non fa danno ma non serve, e spegnerla
  riduce il calcolo senza cambiare quasi niente nel risultato. Fra le
  mitigazioni è quella con il miglior rapporto fra guadagno e costo, perché non
  richiede calcolo aggiuntivo.

La guida non è però un errore da correggere a ogni costo. Senza di essa i
modelli condizionati al testo producono immagini che seguono la richiesta
troppo poco per essere utili, e con la guida le metriche percettive sono molto
migliori. La distanza dalla distribuzione condizionata è un compromesso
deliberato.

`````

## Guidare con qualunque misura, senza riaddestrare

`````{tab} Elementare

La riga di Bayes non richiede che la seconda bussola provenga da un
classificatore. Richiede soltanto una misura di quanto un'immagine è vicina a
ciò che si vuole, e che questa misura si possa derivare, cioè che sappia
rispondere alla domanda «in quale direzione devo ritoccare i pixel per
migliorare un po’?».

La misura può essere qualsiasi cosa: la somiglianza a una fotografia di
riferimento, la fedeltà a un disegno di contorni, il rispetto di una palette di
colori, l'assenza di volti riconoscibili, il giudizio di un modello che valuta
la qualità estetica; e, fuori dalle immagini, l'energia di una molecola o
l'aderenza a una legge fisica. Nessuna di queste misure richiede di modificare
il modello generativo.

Lo svantaggio è che ogni passo della generazione diventa più lento. Per sapere
in quale direzione ritoccare i pixel bisogna ripercorrere la rete all'indietro,
quindi un passo guidato la attraversa due volte invece di una, all'andata e al
ritorno. Poiché il modello non si sta addestrando, al ritorno si calcola
soltanto la correzione dei pixel e non quella dei pesi: per questo il ritorno
richiede tanto calcolo quanto l'andata, e un passo guidato dura quasi il
doppio.

Perché il metodo funzioni serve un accorgimento decisivo: [la misura va
applicata non all'immagine rumorosa che si ha in mano, ma alla stima
dell'immagine pulita, che il modello sa già produrre in ogni
istante]{.pt-matita}. Un misuratore di qualità estetica, davanti a
un'immagine mezza distrutta dal rumore, risponde a caso, e la direzione che
indica è soltanto rumore; davanti alla stima di come quell'immagine sarà alla
fine, risponde in modo sensato. Per questo la maggior parte dei metodi che
aggiungono vincoli a un modello di diffusione senza riaddestrarlo passa da
quella stima.

Scegliendo la misura in un modo particolare, la stessa idea si applica a
un'intera famiglia di problemi. Ricostruire la parte mancante di una foto,
ricavare i dettagli da un'immagine troppo piccola, rimettere a fuoco una foto
mossa, ricostruire una TAC dalle sue proiezioni: sono problemi che pongono
tutti la stessa domanda, «quale immagine, passata attraverso questo
apparecchio, avrebbe prodotto ciò che ho misurato?». Da un problema all'altro
cambia l'apparecchio, mentre il procedimento resta lo stesso, e il modello di
diffusione fa da memoria di come è fatta un'immagine plausibile.

Il metodo ha un limite: è un'approssimazione, e non un calcolo esatto. La
stima dell'immagine pulita è infatti una media su tutte le immagini finali
possibili, e all'inizio del percorso quella media è sfocata, per cui la spinta
che ne deriva è imprecisa. Se alla misura si dà troppo peso si ottengono
immagini che la soddisfano ma non somigliano più a niente, perché la spinta le
ha portate fuori dal territorio delle immagini plausibili; se le si dà troppo
poco peso si ottengono immagini bellissime che non rispettano la misura.

`````

`````{tab} Superiore

La **guida senza addestramento** (*training-free guidance*) sostituisce
$\nabla\log p_t(c\mid\mathbf{x}_t)$ con il gradiente di una funzione di merito
$h$ qualsiasi, valutata sulla stima del dato pulito:

$$
\tilde{\boldsymbol{\epsilon}} = \boldsymbol{\epsilon}_\theta
- \eta_t\,\sigma_t\,
\nabla_{\mathbf{x}_t}\, h\big(\hat{\mathbf{x}}_0(\mathbf{x}_t)\big),
\qquad
\hat{\mathbf{x}}_0 = \frac{\mathbf{x}_t
- \sigma_t\boldsymbol{\epsilon}_\theta}{\alpha_t} ,
$$

dove $\eta_t>0$ è la forza della spinta, che si fa crescere man mano che il
rumore diminuisce (non si usa la lettera $\lambda$ perché nel capitolo ha già
due usi, il peso dell'ELBO e il logaritmo del rapporto segnale-rumore). Il
gradiente rispetto a $\mathbf{x}_t$ attraversa la rete, quindi ogni passo
guidato richiede una passata all'indietro in più.

[La giustificazione poggia su due passaggi, e solo il primo è
esatto]{.pt-matita}. Il primo è la formula di Tweedie, che esprime la stima del
dato pulito come media a posteriori, $\hat{\mathbf{x}}_0 =
\mathbb{E}[\mathbf{x}_0\mid\mathbf{x}_t]$: si tratta di un'identità, non di
un'approssimazione, e vale a rete ottima, cioè quando
$\boldsymbol{\epsilon}_\theta$ coincide con
$\mathbb{E}[\boldsymbol{\epsilon}\mid\mathbf{x}_t]$. Il secondo passaggio è lo
scambio fra la media e la funzione,
$\log\mathbb{E}[e^{h(\mathbf{x}_0)}\mid\mathbf{x}_t]\approx
h(\mathbb{E}[\mathbf{x}_0\mid\mathbf{x}_t])$, dove la verosimiglianza è
$e^{h}$ perché $h$ prende il posto di $\log p(c\mid\mathbf{x}_0)$. Questo
scambio introduce il cosiddetto **divario di Jensen** (*Jensen gap*)
{cite}`chung2023dps`: è nullo quando $e^{h}$ è affine in $\mathbf{x}_0$ o
quando la posteriore si concentra in un punto, ed è tanto più grande quanto più
la posteriore è larga, cioè per $t$ grande. È questa la ragione formale per cui
la guida si applica con peso crescente verso la fine, e per cui i metodi
migliori stimano anche la covarianza della posteriore invece di usare la sola
media.

Questa famiglia di metodi tratta i problemi inversi in modo uniforme.
Scegliendo $h(\mathbf{x}) =
-\lVert \mathbf{A}\mathbf{x}-\mathbf{y}\rVert^2$, dove $\mathbf{A}$ è
l'operatore di misura e $\mathbf{y}$ la misura osservata, si ottengono
l'inpainting (l'operatore è una maschera), la super-risoluzione (un
sottocampionamento), il deblurring (una convoluzione) e la ricostruzione
tomografica, tutti con lo stesso codice e un $\mathbf{A}$ diverso. Il modello
di diffusione fa da prior, e il risultato è un campionamento approssimato
dalla posteriore $p(\mathbf{x}\mid\mathbf{y})$.

Il limite del metodo è proprio lo scambio fra funzione e media: si campiona da
un'approssimazione della posteriore, e non dalla posteriore. Con $\eta$ grande
il campione soddisfa il vincolo ma esce dalla varietà dei dati; con $\eta$
piccolo resta plausibile ma non soddisfa il vincolo. Per questo compromesso
non esiste una scelta canonica.

`````

## Quando la guida non basta: piegare il modello

`````{tab} Elementare

La guida agisce al momento della generazione e lascia il modello com'è. Esiste
anche un'altra strada, più costosa e più profonda: modificare il modello
stesso, in modo che produca direttamente il risultato voluto.

Per modificare il modello ci sono due approcci. Il primo tratta il percorso di
generazione come una sequenza di decisioni e usa gli strumenti del
reinforcement learning: si genera un'immagine, si dà un voto al risultato, e si
rendono più probabili i passi che hanno portato ai voti alti. Il voto può
venire da un giudice automatico, addestrato a prevedere il gradimento umano,
oppure da una misura oggettiva, come «quanto il testo descrive l'immagine».

Il secondo approccio fa a meno del giudice. Si raccolgono coppie di immagini
ottenute dalla stessa richiesta, ogni coppia con l'indicazione di quale delle
due immagini piace di più, e si addestra il modello a rendere più probabile
l'immagine preferita e meno probabile l'altra. In questo modo si evita il
passaggio più fragile dell'intero procedimento, cioè addestrare un giudice che
resti affidabile.

Questo secondo approccio regge grazie a un accorgimento. Non si guarda quanto
il modello ritiene probabile l'immagine preferita, ma di quanto la ritiene più
probabile rispetto a prima dell'addestramento: si tiene da parte una copia
congelata del modello di partenza, e la probabilità si confronta sempre con
quella assegnata dalla copia. Senza questo confronto, il modo più rapido di
rendere probabile l'immagine preferita sarebbe dimenticare tutto il resto.

Resta però un pericolo, che riguarda tutti e due gli approcci: [un modello
addestrato a massimizzare un voto impara a massimizzare quel voto, non la
qualità che il voto doveva misurare]{.pt-matita}. Se il giudice premia i
colori saturi, perché nei dati di addestramento le foto belle erano sature, il
modello impara a saturare tutto; se premia le immagini ricche di dettagli, il
modello impara a riempirle di dettagli inutili. Nel secondo approccio il
giudice non c'è, ma il voto c'è ancora, nascosto dentro le coppie: la
preferenza raccolta è quella delle persone che hanno guardato le immagini, e il
modello impara a piacere a quelle persone, in quelle condizioni. Il fenomeno si
chiama *reward hacking*, e la {doc}`sezione sull'esplorazione e la ricompensa
</DeepReinforcementLearning/esplorazione-e-ricompensa>` lo descrive per esteso.

`````

`````{tab} Superiore

Le tecniche che modificano il modello appartengono a due famiglie, entrambe
importate dall'allineamento dei modelli linguistici e descritte nella
{doc}`sezione sul post-addestramento </Transformers/post-training>`.

**Ottimizzazione della ricompensa.** La catena di denoising si tratta come un
processo decisionale di Markov, in cui lo stato è $\mathbf{x}_t$, l'azione è
il passo verso $\mathbf{x}_{t-1}$ e la ricompensa $r(\mathbf{x}_0,c)$ viene
assegnata solo alla fine. Sulla catena si applica un gradiente di policy
{cite}`black2024training`; in alternativa, quando la ricompensa è
differenziabile, si retropropaga direttamente attraverso il campionatore, ma
per farlo occorre tenere in memoria l'intera traiettoria o ricalcolarla a
tratti.

**Ottimizzazione diretta della preferenza.** Date coppie $(\mathbf{x}^+,
\mathbf{x}^-)$ per lo stesso $c$, si massimizza un obiettivo che dipende dal
rapporto fra le verosimiglianze del modello corrente e del modello di
riferimento, senza addestrare un modello di ricompensa. Nella versione per la
diffusione la log-verosimiglianza, che è intrattabile, si sostituisce con il
suo limite variazionale {cite}`wallace2024diffusion`. L'obiettivo che ne
risulta si valuta su un singolo passo di rumore campionato, cioè senza
percorrere la traiettoria. Per ogni coppia servono quattro valutazioni della
rete: due modelli, quello corrente e quello di riferimento, ciascuno su due
immagini. Il passaggio all'indietro, però, si fa soltanto per il modello
corrente, perché quello di riferimento resta fermo.

Il fallimento tipico è il *reward hacking*. Il modello di ricompensa è una
funzione appresa su una certa distribuzione di immagini, e [l'ottimizzazione
porta le immagini generate fuori da quella distribuzione, dove la ricompensa è
alta e la qualità no]{.pt-matita}. Nella seconda famiglia la ricompensa non è
un modello a parte, ma resta implicita nel rapporto fra le verosimiglianze, e
il difetto si sposta sulle preferenze raccolte invece di sparire. Le
contromisure standard sono un termine di regolarizzazione verso il modello di
partenza (una divergenza KL, con il suo coefficiente), la raccolta periodica di
nuove preferenze sulle immagini del modello corrente e l'interruzione
anticipata guidata da una valutazione indipendente. Nessuna delle tre elimina
il problema: tutte si limitano a rallentarlo.

`````

## In quale tratto del percorso nasce lo spostamento

Se il danno si concentra in un tratto del percorso, basta spegnere la guida in
quel tratto per evitarne buona parte, senza aggiungere calcolo. Per scoprire
quale sia il tratto, accendiamo la guida in una sola finestra di tempo per
volta e misuriamo di quanto si è spostato il centro alla fine. Le finestre
devono avere tutte la stessa ampiezza, altrimenti l'effetto della loro durata
si confonderebbe con quello del livello di rumore.

```python
def genera_a_intervallo(forza, da, a, n=20000, passi=400):
    rng = np.random.default_rng(0)
    x = rng.normal(size=n)
    ts = np.linspace(1.0, T_MIN, passi + 1)
    divari = []
    for i in range(passi):
        t, dt = ts[i], ts[i + 1] - ts[i]
        libero = score_libero(x, t)
        divario = score_condizionato(x, t, 1) - libero
        # fuori dalla finestra la forza torna a uno, cioe' nessuna spinta
        # in piu' di quella che il teorema di Bayes autorizza
        qui = forza if da <= t <= a else 1.0
        if qui != 1.0:
            divari.append(np.abs(divario).mean())
        x = x + dt * (-0.5 * beta(t) * x
                      - 0.5 * beta(t) * (libero + qui * divario))
    return x, np.mean(divari)

def riga(nome, ris):
    x, divario = ris
    print(f"{nome:22} {x.mean():+.3f}   {x.std():.3f}    "
          f"{x.mean() - 1.5:+.3f}   {divario:.3f}")

print(f"{'':22} media  larghezza  scarto  divario")
print(f"{'bersaglio':22} +1.500   0.500")
riga("guida sempre accesa", genera_a_intervallo(7.5, 0.0, 1.0))
for da, a in ((0.8, 1.0), (0.6, 0.8), (0.4, 0.6), (0.2, 0.4), (0.0, 0.2)):
    riga(f"accesa fra {da} e {a}", genera_a_intervallo(7.5, da, a))
# ->                        media  larghezza  scarto  divario
# -> bersaglio              +1.500   0.500
# -> guida sempre accesa    +2.570   0.247    +1.070   0.052
# -> accesa fra 0.8 e 1.0   +1.661   0.492    +0.161   0.028
# -> accesa fra 0.6 e 0.8   +2.030   0.417    +0.530   0.119
# -> accesa fra 0.4 e 0.6   +2.199   0.232    +0.699   0.203
# -> accesa fra 0.2 e 0.4   +1.857   0.240    +0.357   0.137
# -> accesa fra 0.0 e 0.2   +1.546   0.427    +0.046   0.027
```

La misura dà un risultato netto: [il danno nasce a metà del
percorso]{.pt-matita}. Accesa soltanto nel primo quinto del percorso, dove il
rumore è massimo, la guida sposta il centro di $0{,}161$; accesa soltanto
nell'ultimo quinto, dove i campioni sono ormai vicini ai dati, di $0{,}046$;
nella fascia fra $0{,}4$ e $0{,}6$, di $0{,}699$. Lo spostamento (la colonna
«scarto») segue a grandi linee la distanza fra i due punteggi (la colonna
«divario»), che vale $0{,}028$ nel primo quinto, $0{,}027$ nell'ultimo e
$0{,}203$ in mezzo.

Il legame fra scarto e divario spiega il risultato. A rumore massimo
l'immagine è ancora soltanto grana, la classe non si distingue e i due
punteggi indicano quasi la stessa direzione: moltiplicare per sette e mezzo
una differenza quasi nulla produce uno spostamento piccolo. Alla fine del
percorso il soggetto è ormai deciso, e i due punteggi tornano a coincidere. Nel
tratto intermedio, invece, divergono, e la moltiplicazione per sette e mezzo
produce uno spostamento grande.

Si noti che gli scarti delle cinque finestre non si sommano, e non c'è ragione
che lo facciano: $0{,}161$ più $0{,}530$ e così via dà un totale maggiore di
$1{,}070$. Un campione spinto fuori strada in una finestra, infatti, nelle
finestre successive incontra il punteggio condizionato non amplificato, che lo
riporta in parte verso la distribuzione dei dati della classe; per questo le
spinte delle varie finestre si riassorbono in parte invece di accumularsi per
intero.

La misura ha però un limite: il banco non dice dove convenga accendere la guida
nei modelli veri. Nella pratica, anzi, si fa l'opposto di quanto suggeriscono
questi numeri: la guida si accende nel tratto centrale e si spegne ai due
estremi {cite}`kynkaanniemi2024guidance`. La contraddizione è solo
apparente, perché al banco manca metà del quadro. Ad alto rumore due gaussiane
si confondono del tutto, mentre in un modello vero la richiesta decide la
composizione fin dai primi passi e le due predizioni restano lontane: è lì che
la guida fa davvero danno. A basso rumore, poi, un banco a una dimensione non
ha dettagli fini da saturare.

In definitiva, i numeri del banco misurano il danno della guida solo dove il
banco è in grado di produrlo. Con una gaussiana sola per classe, poi, il banco
non può mostrare affatto il beneficio della guida, cioè la ragione per cui la
si usa.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Tutte le guide derivano da una riga di Bayes: la direzione verso «immagini
  credibili che contengono un gatto» è la somma della direzione verso
  «immagini credibili» e della direzione verso «cose che sembrano gatti». Il
  modello conosce già la prima direzione; la seconda è tutto ciò che la
  richiesta aggiunge.
- Quella riga giustifica la somma delle due bussole così come sono. Alzare il
  peso della guida oltre uno spinge più in là di quanto il calcolo autorizzi,
  con un effetto misurabile: sul banco di prova la distribuzione si restringe
  alla metà, e il suo centro finisce nella coda, in una zona dove si trovava un
  esempio su sessanta.
- La guida, però, non è un difetto da eliminare: senza di essa il modello
  segue la richiesta così poco che il risultato non serve a niente. Il suo
  effetto sulla distribuzione si accetta di proposito.
- I rimedi sono tre, e il meno costoso non aggiunge calcolo: accendere la
  guida solo in un tratto del percorso. Sul banco lo scarto si concentra a metà
  percorso, dove le due bussole divergono di più; ai due estremi, dove indicano
  quasi la stessa direzione, la guida non sposta quasi niente. Il banco è però
  troppo semplice per dire dove accenderla: nei modelli veri le due bussole
  restano lontane fin dai primi passi, e chi usa la guida la tiene accesa nel
  tratto centrale e la spegne ai due estremi, perché all'inizio fa danno e alla
  fine non serve.
- La seconda bussola può venire da qualunque misura che sappia dire in quale
  direzione ritoccare i pixel: la somiglianza a una foto, il rispetto di un
  contorno, il gradimento estetico, l'energia di una molecola. Il modello non
  va riaddestrato, ma ogni passo richiede quasi il doppio del calcolo.
  L'accorgimento decisivo è applicare la misura alla stima dell'immagine
  pulita, non all'immagine rumorosa.
- Se la guida non basta si modifica il modello, con il reinforcement learning
  o con le preferenze raccolte a coppie. In entrambi i casi il pericolo è lo
  stesso: un modello che massimizza un voto impara a massimizzare quel voto,
  non la qualità che il voto doveva misurare.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- $\nabla\log p_t(\mathbf{x}\mid c) = \nabla\log p_t(\mathbf{x}) +
  \nabla\log p_t(c\mid\mathbf{x})$: classifier guidance stima il secondo
  termine con un classificatore addestrato sui dati rumorosi,
  classifier-free con la differenza fra due predizioni della stessa rete.
- Per $w=1$ la guida senza classificatore campiona dalla condizionata; per
  $w>1$ non campiona da $q_w\propto p\,p(c\mid\cdot)^w$, contrariamente a
  quanto si legge spesso, perché inclinazione e diffusione non commutano
  {cite}`bradley2024classifier`. A $w=7{,}5$ il campionatore dà media
  $2{,}570$ e deviazione $0{,}247$ contro $1{,}508$ e $0{,}490$ dell'inclinata.
- Mitigazioni: CFG rescale (riporta la scala a quella della predizione
  condizionata, e mescola con la predizione guidata), dynamic thresholding
  (satura a un quantile), intervallo di guida (guida solo in un tratto). Sul
  banco lo scarto si concentra a metà percorso: guidare soltanto nell'ultimo
  quinto lo riduce da $1{,}070$ a $0{,}046$, ma solo perché lì la guida non fa
  quasi niente. Nei modelli veri si guida nella fascia centrale e si spegne la
  guida agli estremi {cite}`kynkaanniemi2024guidance`. Ad alto rumore, infatti,
  le due predizioni, che sul banco sono quasi uguali, in un modello vero
  restano lontane, e la guida fa danno; a basso rumore non serve.
- Guida senza addestramento: si sostituisce il secondo termine con $\nabla
  h(\hat{\mathbf{x}}_0)$, per una qualsiasi $h$ derivabile. Il metodo tratta
  inpainting, super-risoluzione, deblurring e tomografia con lo stesso codice,
  e poggia su due passaggi: la formula di Tweedie, che è esatta, e lo scambio
  $\log\mathbb{E}[e^{h(\mathbf{x}_0)}]\approx h(\mathbb{E}[\mathbf{x}_0])$, che
  introduce un divario di Jensen sulla verosimiglianza $e^{h}$, tanto maggiore
  quanto più la posteriore è larga.
- Allineamento: gradiente di policy sulla catena di denoising vista come
  MDP, oppure ottimizzazione diretta della preferenza su coppie. Il fallimento
  tipico è il *reward hacking*, che la regolarizzazione KL rallenta senza
  risolvere.
```
`````

La guida lascia intatto il modello e aggiunge calcolo a ogni generazione;
l'allineamento modifica il modello una volta sola, e concentra il calcolo
aggiuntivo nell'addestramento. Le due tecniche hanno in comune il modo di
sbagliare, cioè spingere verso un bersaglio più stretto di quello voluto, e in
entrambi i casi l'effetto si può misurare prima, invece di scoprirlo dopo.

Tutte queste tecniche presuppongono che lo stato su cui si lavora sia fatto di
numeri, a cui si può aggiungere rumore un poco alla volta. Un pixel è un
numero, e aumentarlo di un centesimo ha senso. Una parola invece non lo è: fra
«gatto» e «cane» non c'è niente in mezzo, e sommare rumore gaussiano a un
simbolo non produce un simbolo un po’ più rumoroso, non produce niente.
