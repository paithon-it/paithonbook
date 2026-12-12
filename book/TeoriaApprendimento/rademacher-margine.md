---
titolo_ricerca: "Complessità di Rademacher e margine nei modelli lineari"
descrizione: "Una misura di complessità che dipende dai dati: la complessità di
  Rademacher, che insegue etichette casuali, e il margine delle funzioni
  lineari."
---
# Una complessità misurata sui dati: Rademacher e il margine

La dimensione VC si calcola una volta per tutte, guardando soltanto la famiglia
di regole.

Esiste però un altro modo di misurare quanto una famiglia sia ricca, che si
calcola sui dati stessi: si chiede alla famiglia di adattarsi a etichette
casuali, che sono puro rumore, e si guarda quanto ci riesce. Da questa prova
nasce la **complessità di Rademacher**. La stessa misura spiega perché un
margine ampio fra le classi, quello che la {doc}`SVM </MachineLearning/svm>`
rende massimo, conta più della dimensione dello spazio in cui le classi si
separano, cioè del numero di coordinate di ogni punto.

## La complessità di Rademacher: inseguire etichette casuali

`````{tab} Elementare

Per capire se una famiglia di regole è troppo ricca, la si mette alla prova su
un compito impossibile: la prova delle monete. Si prendono gli esempi, si
cancella la risposta giusta di ciascuno e al suo posto si lancia una moneta:
testa vuol dire «sì», croce vuol dire «no». Poi si cerca, fra le regole della
famiglia, quella che dà la stessa risposta della moneta il maggior numero di
volte. È il gioco del righello della dimensione VC, con una differenza:
l'avversario non sceglie i colori con malizia, li decide lanciando una moneta.
Le monete non hanno niente da insegnare: se una regola le indovina, o è un
caso, o la famiglia è così ricca da potersi adattare a qualunque risposta.

La prova si ripete molte volte, ogni volta con monete nuove, e a ogni
ripetizione si dà un punteggio alla regola migliore: le monete indovinate meno
quelle sbagliate, in proporzione al totale. Una regola che le indovina tutte
ottiene uno, una che ne indovina la metà ottiene zero, e una che ne indovina
sette su dieci ottiene quattro decimi (sette giuste meno tre sbagliate, diviso
dieci). In particolare una famiglia che frantuma i punti ottiene uno a ogni
ripetizione: comunque cadano le monete, ha una regola che le indovina tutte.

Una famiglia che su dieci esempi indovina le monete quasi alla perfezione
somiglia a chi ha una spiegazione per tutto: se poi indovina anche le risposte
vere, il suo successo non significa niente, perché ci sarebbe riuscita con
quasi qualunque risposta. Il successo di una famiglia che sulle monete
resta vicina allo zero, invece, significa qualcosa.

La media di questi punteggi si chiama complessità di Rademacher, dal nome del
matematico Hans Rademacher, che studiò successioni di più uno e meno uno che si
comportano come monete lanciate a caso. [Rispetto alla dimensione VC ha un
pregio: si misura sugli esempi che si hanno, e non sul caso peggiore
immaginabile]{.pt-matita}. Se ad esempio i punti stanno tutti lungo una linea,
lo stesso righello può soltanto tagliare la fila in due, con un colore per
parte, e quindi indovina le monete peggio che su punti sparsi nel foglio. La
complessità di Rademacher se ne accorge, perché si misura proprio su quei
punti; la dimensione VC no.

Con questa misura si ottiene una garanzia della stessa forma di quella della
dimensione VC: l'errore vero resta sotto la somma dell'errore sugli esempi, del
punteggio sulle monete e di una piccola quantità che si riduce al crescere del
numero degli esempi. Anche il punteggio sulle monete scende quando gli esempi
aumentano: una famiglia che indovina senza fatica dieci monete ne indovina
mille molto peggio.

Resta un inconveniente pratico: trovare la regola che indovina più monete può
richiedere un calcolo lunghissimo, e per molte famiglie ci si accontenta di una
stima per eccesso del punteggio.

`````

`````{tab} Superiore

Definiamo la **complessità di Rademacher empirica** di una famiglia
$\mathcal{G}$ di funzioni a valori reali, rispetto a un campione
$S=(z_1,\dots,z_m)$, come

$$
\hat{\mathfrak{R}}_S(\mathcal{G}) =
\mathbb{E}_{\boldsymbol{\sigma}}\Big[\sup_{g\in\mathcal{G}}
\frac{1}{m}\sum_{i=1}^{m}\sigma_i\, g(z_i)\Big],
$$

dove $\sigma_1,\dots,\sigma_m$ sono indipendenti e uniformi su $\{-1,+1\}$ e
prendono il nome di **variabili di Rademacher**. Il sup misura la correlazione
migliore che la famiglia raggiunge con un rumore puro. La complessità di
Rademacher propriamente detta è la media della complessità empirica sui
campioni,
$\mathfrak{R}_m(\mathcal{G})=\mathbb{E}_{S\sim\mathcal{D}^m}\big[\hat{\mathfrak{R}}_S(\mathcal{G})\big]$.

Nel caso della classificazione binaria, cioè per
$\mathcal{H}\subseteq\{-1,+1\}^{\mathcal{X}}$ con perdita 0-1, con probabilità
almeno $1-\delta$ valgono per ogni $h\in\mathcal{H}$ le disuguaglianze (Mohri e
colleghi {cite}`mohri2018foundations`, teorema 3.5)

$$
R(h) \le \hat{R}_S(h) + \mathfrak{R}_m(\mathcal{H}) + \sqrt{\frac{\log\frac{1}{\delta}}{2m}},
\qquad
R(h) \le \hat{R}_S(h) + \hat{\mathfrak{R}}_S(\mathcal{H}) + 3\sqrt{\frac{\log\frac{2}{\delta}}{2m}} .
$$

Si noti che davanti alla complessità la costante è $1$, e non il $2$ del
teorema generale per funzioni a valori in $[0,1]$, perché la famiglia delle
perdite 0-1 ha complessità pari alla metà di quella di $\mathcal{H}$. La
dimostrazione usa la disuguaglianza di McDiarmid, che concentra il sup delle
deviazioni attorno alla sua media. Poi la stessa simmetrizzazione impiegata
per il limite VC trasforma quella media in una correlazione con segni casuali
{cite}`koltchinskii2001rademacher,bartlett2002rademacher`.

La seconda disuguaglianza è **dipendente dai dati**: $\hat{\mathfrak{R}}_S$ si
calcola sul campione osservato, e così premia i campioni favorevoli, ad
esempio quelli con i punti allineati, su cui le dicotomie realizzabili sono
poche.

Il legame con la teoria VC passa per il lemma di Massart (teorema 3.7), da cui
segue, per le famiglie a valori $\pm1$,
$\mathfrak{R}_m(\mathcal{H})\le\sqrt{2\log\Pi_{\mathcal{H}}(m)/m}$ (corollario
3.8). Maggiorando la funzione di crescita con il lemma di Sauer si ritrova
l'ordine $O\big(\sqrt{d\log m/m}\big)$ della garanzia VC. Ne segue che [a meno
delle costanti la garanzia di Rademacher non è mai peggiore di quella VC, e sui
dati favorevoli è migliore]{.pt-matita}.

L'inconveniente è di natura computazionale: calcolare $\hat{\mathfrak{R}}_S$
richiede di minimizzare il rischio empirico su etichette casuali, un problema
che per alcune famiglie è NP-difficile. Per questo, in pratica, la si maggiora
invece di calcolarla.

`````

## Il margine delle funzioni lineari

Consideriamo ora, in qualunque dimensione, le funzioni lineari
$\mathbf{x}\mapsto\mathbf{w}^\top\mathbf{x}$ in cui la lunghezza del vettore dei
pesi (la norma) è limitata: $\lVert\mathbf{w}\rVert\le\Lambda$. È la famiglia
su cui lavora una SVM, e per essa il calcolo della complessità è breve e dice
qualcosa che la dimensione VC non può dire.

`````{tab} Elementare

Prendi due righelli: uno qualsiasi, e uno che fra i punti dei due colori deve
lasciare libera una strada larga. Il secondo ha meno libertà del primo, perché
per molte colorazioni una strada così larga non trova posto fra i punti. È la
strada più larga della {doc}`sezione sulle SVM </MachineLearning/svm>`, e
obbligare il righello a lasciarla è anche un modo per tenere bassa la ricchezza
della famiglia.

La larghezza della strada, però, va misurata rispetto a quanto sono sparsi i
punti. Una strada larga un metro, fra punti sparsi su un chilometro, è un
sentiero; fra punti raccolti in una stanza è un'autostrada. [Conta quindi il
rapporto fra la larghezza della strada (il margine, come lo chiama la SVM) e
l'ingombro dei punti]{.pt-matita}, ed è da questo rapporto che dipende il
punteggio del righello sulle monete.

Non conta invece il numero di direzioni in cui i punti possono stare. Su un
foglio un righello qualsiasi frantuma tre punti; in uno spazio con mille
direzioni ne frantuma mille e uno. Con mille esempi, che sono meno dei punti
che il righello riesce a frantumare, la dimensione VC non garantisce più niente.

Per il righello con la strada larga, però, a parità di rapporto fra larghezza
e ingombro, il tetto al punteggio sulle monete è lo stesso in mille direzioni e
sul foglio, e la garanzia vale. Il motivo è che la distanza fra due punti non
dipende da quante direzioni ha lo spazio: se due punti di colore diverso
distano un metro e la strada deve essere larga due, nessun righello li separa
lasciando libera la strada, che le direzioni siano due o mille. Per questo una
SVM che trova una strada larga può generalizzare anche quando, con il trucco
del {doc}`kernel </MachineLearning/svm-kernel>`, la cerca in spazi con infinite
direzioni.

Un punto che cade dentro la strada si conta come sbagliato, anche se sta dalla
parte giusta. Chiedere una strada larga, quindi, vuol dire accettare qualche
errore in più sugli esempi, in cambio di una garanzia migliore sugli esempi
nuovi.

C'è poi una trappola: la SVM sceglie la larghezza della strada dopo aver visto
i punti, mentre la garanzia vale per una larghezza decisa prima. Succede lo
stesso con il vincitore di un concorso, scelto proprio perché quel giorno è
andato meglio degli altri: il suo risultato di quel giorno non misura in modo
imparziale le sue capacità. La garanzia resta, ma solo nella versione che vale
per tutte le larghezze insieme, e quella promette un poco di meno.

`````

`````{tab} Superiore

Sia $\mathcal{H}=\{\mathbf{x}\mapsto\mathbf{w}^\top\mathbf{x} :
\lVert\mathbf{w}\rVert\le\Lambda\}$, e supponiamo che i punti stiano in una
palla di raggio $r$. Il termine noto della SVM si assorbe aggiungendo a ogni
punto una coordinata costante $c$, che porta il raggio a $\sqrt{r^2+c^2}$.
Occorre però che il vincolo di norma valga anche per $b/c$, che la SVM non
regolarizza. Sotto queste ipotesi vale (Mohri e colleghi, teorema 5.10; per i
kernel, teorema 6.12)

$$
\hat{\mathfrak{R}}_S(\mathcal{H}) \le \sqrt{\frac{r^2\Lambda^2}{m}},
$$

e la dimostrazione richiede due righe. Il sup su $\mathbf{w}$ si calcola con la
disuguaglianza di Cauchy-Schwarz,
$\sup_{\lVert\mathbf{w}\rVert\le\Lambda}\frac{1}{m}\mathbf{w}^\top\sum_i\sigma_i\mathbf{x}_i
=\frac{\Lambda}{m}\big\lVert\sum_i\sigma_i\mathbf{x}_i\big\rVert$. Per la
disuguaglianza di Jensen, poi,
$\mathbb{E}\lVert\sum_i\sigma_i\mathbf{x}_i\rVert\le\big(\sum_i\lVert\mathbf{x}_i\rVert^2\big)^{1/2}\le
r\sqrt{m}$, perché i termini incrociati hanno media nulla. Osserviamo che la
dimensione dello spazio non compare da nessuna parte.

La **perdita di margine** (*margin loss*) è una funzione a rampa: vale $1$ per
$y\,h(\mathbf{x})\le 0$ e scende linearmente fino a $0$ per
$y\,h(\mathbf{x})\ge\rho$. Penalizza quindi anche gli esempi classificati
correttamente, ma con un margine minore di $\rho$. La frazione degli esempi con
$y\,h(\mathbf{x})\le\rho$ maggiora la perdita media sul campione, e nel limite
superiore del rischio può prenderne il posto. Indichiamo con
$\hat{R}_{S,\rho}(h)$ il rischio empirico per questa perdita e con $R(h)$
l'errore del classificatore $\mathrm{sgn}\,h$, cioè
$\Pr[y\,h(\mathbf{x})\le 0]$. Il limite di margine per le funzioni lineari
(corollario 5.11) è allora

$$
R(h) \le \hat{R}_{S,\rho}(h) + 2\sqrt{\frac{r^2\Lambda^2/\rho^2}{m}}
+ \sqrt{\frac{\log\frac{1}{\delta}}{2m}} ,
$$

che si ottiene inserendo la maggiorazione appena dimostrata nel limite generale
$R(h)\le\hat{R}_{S,\rho}(h)+\frac{2}{\rho}\mathfrak{R}_m(\mathcal{H})+\sqrt{\log(1/\delta)/(2m)}$
(teorema 5.8).

In altri termini, [conta il rapporto $r\Lambda/\rho$, l'inverso del margine
normalizzato, e non la dimensione $n$ dello spazio]{.pt-matita}. Per gli
iperpiani senza vincolo sui pesi, invece, si ha $\mathrm{VCdim}=n+1$ se c'è il
termine noto, come nella SVM, e $n$ se manca; con $m\le n+1$ il limite VC è
vuoto. Il problema del massimo margine della SVM, $\min\lVert\mathbf{w}\rVert$
a margine funzionale unitario, minimizza direttamente quel rapporto.

Il limite, però, vale per $\rho$ e $\Lambda$ fissati prima di vedere il
campione, come Mohri e colleghi precisano subito dopo il teorema 5.8, mentre la
SVM sceglie il margine in base ai dati. Riscalando $\mathbf{w}$ ci si riduce al
caso $\Lambda=1$, in cui $\rho$ è il margine geometrico. Serve allora la
versione del limite che vale simultaneamente per tutti i $\rho\in(0,r]$, e
quindi anche per il margine trovato dalla SVM. Questa versione (teorema 5.9) ha
la costante $4/\rho$ al posto di $2/\rho$ davanti alla complessità, un termine
aggiuntivo $\sqrt{\log\log_2(2r/\rho)/m}$ e $\log(2/\delta)$ al posto di
$\log(1/\delta)$.

Con questa correzione il limite vale invariato anche nello spazio di Hilbert a
nucleo riproducente del {doc}`kernel trick </MachineLearning/svm-kernel>`, con
$r^2=\sup_{\mathbf{x}} K(\mathbf{x},\mathbf{x})$. Fornisce quindi una
giustificazione teorica del fatto che una SVM a kernel gaussiano generalizzi
quando trova un margine ampio, benché la sua famiglia abbia dimensione VC
infinita.

`````

Calcoliamo ora la complessità di Rademacher empirica delle funzioni lineari con
pesi di lunghezza al più uno ($\Lambda=1$), su punti presi a caso sulla sfera
di raggio uno ($r=1$: tutti a distanza uno dall'origine), in dimensione due e
in dimensione mille. La confrontiamo poi con il suo limite superiore, il tetto
$r\Lambda/\sqrt{m}$, che qui vale $1/\sqrt{m}$. Accanto mettiamo i termini di
complessità che le due garanzie aggiungono all'errore sugli esempi: quello
della garanzia di margine, per un margine richiesto $\rho=0{,}5$, e quello
della garanzia VC per gli iperpiani.

```python
import numpy as np
from math import e, log, sqrt

rng = np.random.default_rng(2)

def rademacher_lineare(X, norma_w=1.0, estrazioni=2000):
    """Complessità di Rademacher empirica di {x -> w.x : ||w|| <= norma_w}.
    Il massimo su w si fa a mano: per Cauchy-Schwarz vale
    norma_w / m * ||somma_i sigma_i x_i||, e resta da mediare sulle monete."""
    m = len(X)
    sigma = rng.choice([-1.0, 1.0], size=(estrazioni, m))
    return norma_w / m * np.linalg.norm(sigma @ X, axis=1).mean()

def sulla_sfera(m, n):
    X = rng.standard_normal((m, n))
    return X / np.linalg.norm(X, axis=1, keepdims=True)   # tutti con ||x|| = 1

RHO = 0.5                                    # il margine richiesto
for n in (2, 1000):
    for m in (10, 100, 1000):
        rad = rademacher_lineare(sulla_sfera(m, n))
        # i due termini: margine (2/rho) e VC (iperpiani col termine noto: n+1)
        margine = 2 / RHO * rad
        vc = (sqrt(2 * (n + 1) * log(e * m / (n + 1)) / m)
              if m > n + 1 else float("inf"))
        print(f"n={n:>4} m={m:>4}: Rademacher {rad:.4f}",
              f"(tetto {1 / sqrt(m):.4f}); margine {margine:.3f}, VC {vc:.3f}")
```

```text
n=   2 m=  10: Rademacher 0.2812 (tetto 0.3162); margine 1.125, VC 1.150
n=   2 m= 100: Rademacher 0.0896 (tetto 0.1000); margine 0.359, VC 0.520
n=   2 m=1000: Rademacher 0.0283 (tetto 0.0316); margine 0.113, VC 0.202
n=1000 m=  10: Rademacher 0.3162 (tetto 0.3162); margine 1.265, VC inf
n=1000 m= 100: Rademacher 0.0999 (tetto 0.1000); margine 0.400, VC inf
n=1000 m=1000: Rademacher 0.0316 (tetto 0.0316); margine 0.126, VC inf
```

Il numero stampato come Rademacher è la correlazione migliore con le etichette
casuali che le funzioni lineari raggiungono con pesi di norma al più uno, in
media sulle estrazioni. Non dice quante etichette vengono indovinate (in mille
dimensioni un iperpiano le indovina tutte), ma quanto l'uscita della funzione
riesce ad allinearsi ai loro segni. Ad esempio, con dieci punti sul
cerchio di raggio uno vale $0{,}28$. In due dimensioni i termini delle due
garanzie sono simili, e il maggiore è al più il doppio del minore.

In mille dimensioni, invece, la garanzia VC non esiste più, perché mille esempi
non bastano nemmeno a superare la dimensione VC degli iperpiani. Il termine di
margine, al contrario, ha lo stesso tetto che nel piano, e quasi lo raggiunge.

In mille dimensioni il tetto $1/\sqrt{m}$ viene toccato quasi senza scarto
perché i punti presi a caso, visti come vettori, sono quasi perpendicolari fra
loro. Di conseguenza la loro somma con segni casuali ha quasi la stessa
lunghezza a ogni estrazione, proprio quella che il tetto calcola. Nel
piano, invece, i vettori a volte si sommano e a volte si cancellano: la
lunghezza della somma oscilla da un'estrazione all'altra, e la sua media resta
un po’ sotto il tetto.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- La complessità di Rademacher misura quanto la famiglia riesce a indovinare
  monete lanciate a caso al posto delle risposte vere: più ci riesce, meno
  significa un suo successo sulle risposte vere.
- Si misura sui dati che si hanno, e su dati favorevoli dà garanzie migliori
  della dimensione VC.
- Per un righello che deve lasciare una strada larga conta il rapporto fra la
  larghezza della strada e l'ingombro dei punti, e non il numero di direzioni.
  Questo giustifica il fatto che la SVM, se trova una strada larga, possa
  generalizzare anche con infinite direzioni. I punti che cadono dentro la
  strada contano come errori.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- $\hat{\mathfrak{R}}_S(\mathcal{G})=\mathbb{E}_{\boldsymbol\sigma}\big[\sup_{g}\frac1m\sum_i\sigma_i g(z_i)\big]$;
  per la classificazione binaria
  $R(h)\le\hat{R}_S(h)+\mathfrak{R}_m(\mathcal{H})+\sqrt{\log(1/\delta)/(2m)}$,
  e la versione empirica con $3\sqrt{\log(2/\delta)/(2m)}$.
- Lemma di Massart: $\mathfrak{R}_m\le\sqrt{2\log\Pi_{\mathcal{H}}(m)/m}$,
  quindi a meno delle costanti la garanzia non è mai peggiore di quella VC;
  calcolare la complessità empirica è NP-difficile per alcune famiglie.
- Funzioni lineari con $\lVert\mathbf{w}\rVert\le\Lambda$,
  $\lVert\mathbf{x}\rVert\le r$: $\hat{\mathfrak{R}}_S\le r\Lambda/\sqrt{m}$, e
  il limite di margine
  $R(h)\le\hat{R}_{S,\rho}(h)+2r\Lambda/(\rho\sqrt{m})+\sqrt{\log(1/\delta)/(2m)}$
  non dipende dalla dimensione $n$. Vale per $\rho$ fissato prima dei dati e,
  con un termine aggiuntivo piccolo, per tutti i $\rho$ insieme, come serve
  alla SVM.
```
`````

Il numero delle regole, la dimensione VC e la complessità di Rademacher
considerano la famiglia di regole, da sola o insieme ai dati, e mai il modo in
cui l'algoritmo sceglie una regola al suo interno. Per le SVM questo basta,
perché il vincolo sul margine restringe già la famiglia. Per le reti neurali,
invece, non basta, e a mostrarlo è la prova delle etichette casuali.
