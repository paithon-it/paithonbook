---
titolo_ricerca: "Bootstrap: quanto fidarsi di un numero"
descrizione: "Come si stima l'incertezza di un numero ricampionando i dati:
  l'idea del bootstrap, un calcolo su sessanta stipendi e il legame con il
  bagging."
---
# Il bootstrap: quanto ci credo a questo numero

Il nome più famoso della statistica computazionale è stato scelto in una riga
sola, e con una motivazione quanto mai sbrigativa. Nel 1979 Bradley Efron
presenta un metodo che definisce *più primitivo* del jackknife, lo strumento
che allora si usava, e l'articolo mostra che il jackknife ne è
un'approssimazione lineare. Efron lo chiama *bootstrap* «*for reasons which
will become obvious*», per ragioni che diventeranno ovvie
{cite}`efron1979bootstrap`. Nelle venticinque pagine successive non torna più
su quelle ragioni, e il lettore deve ricavarle da solo.

Il senso, però, si può indovinare, e contiene un vanto. In inglese *to pull
oneself up by one's bootstraps*, sollevarsi tirando i tiranti dei propri
stivali (gli anelli di cuoio cuciti in cima, che servono a infilarli), vuol
dire risollevarsi da soli, senza alcun aiuto, da una situazione senza via
d'uscita. L'immagine è fisicamente impossibile, e sembra impossibile anche ciò
che fa il metodo di Efron: dire quanto è affidabile una stima senza
raccogliere un solo dato in più.[^munch]

[^munch]: L'immagine viene spesso attribuita al barone di Münchhausen, ma
    l'espressione inglese non viene da lì: nel racconto di Rudolf Erich Raspe il
    barone si tira fuori dalla palude, col cavallo, afferrandosi per il codino
    della parrucca. Gli stivali sono un'aggiunta della tradizione
    americana dell'Ottocento, dove la frase nasce come esempio di cosa non si
    può fare, e solo dopo diventa l'elogio di chi si fa da sé.

## Un numero da solo non dice quanto balla

Le accuratezze misurate sugli ensemble, dall’$89\%$ della foresta casuale al
$91\%$ dello stacking, lasciano aperta una domanda: di quanto cambierebbero su
un altro test? Una stima calcolata su un campione ha infatti una
**distribuzione campionaria** (*sampling distribution*): con un altro campione
si otterrebbe un altro numero. La dispersione di questi numeri, misurata dalla
loro deviazione standard, è l’**errore standard** (*standard error*) della
stima.

Il numero stampato, però, non mostra l'errore standard. Un modello che
raggiunge l’$87\%$ di accuratezza lo raggiunge su *questo* test: rifacendo la
prova su altri trecento esempi, quanto otterrebbe? $86\%$? $91\%$? Fra i due
casi c'è una differenza che decide se mettere il modello in produzione.

`````{tab} Elementare

Per alcune quantità la risposta esiste da due secoli. Se la stima è una media,
ad esempio, la statistica ha una formula che dice di quanto ci si può
aspettare che oscilli: si misura quanto sono sparpagliati i dati e si divide
per la radice quadrata del loro numero. Per questo un sondaggio su mille
persone può dichiarare un margine di poco più di tre punti, e il giornalista
lo scrive senza bisogno di rifare il sondaggio.

Il problema è che [quella formula vale per la media e per poco
altro]{.pt-matita}. Restano escluse quasi tutte le quantità che si vogliono
misurare in pratica: la mediana degli stipendi (che descrive lo stipendio
tipico meglio della media, perché non si lascia trascinare verso l'alto da tre
amministratori delegati), l’AUC di un modello, il rapporto fra due grandezze,
la differenza fra le prestazioni di due modelli messi a confronto. Per tutte
queste quantità la formula o non esiste, o vale solo sotto ipotesi che i dati
reali non rispettano.

Prima del 1979 esisteva già uno strumento, il **jackknife**. Togli un dato dal
mucchio, rifai il calcolo senza quel dato, rimettilo al suo posto e passa al
successivo, fino all'ultimo. Quanto i risultati differiscono fra loro dice
quanto oscilla la stima, e sulla media il metodo funziona bene.

Sulla mediana, invece, il jackknife non funziona, e la ragione si vede a
occhio. Prendi sessanta stipendi e mettili in ordine: sessanta è un numero
pari, quindi al centro non c'è uno stipendio solo ma ce ne sono due, e la
mediana sta fra loro. Se ne togli uno, il centro si sposta di un posto e mai di
più, e la nuova mediana è sempre uno di quei due numeri. Sessanta prove che
restituiscono due soli valori fanno sembrare la mediana molto più stabile di
quanto sia: il jackknife sbaglia proprio sulla quantità per cui serviva una
risposta.

Per questa e per le altre quantità senza formula, la risposta corretta
era: se vuoi sapere quanto oscilla, rifai l'indagine venti volte e
guarda quanto cambiano i risultati. In pratica, quasi sempre, l'indagine non
si può rifare, e resta sconosciuto quanto oscilli la stima.

`````

`````{tab} Superiore

Il problema è quello classico dell'inferenza statistica. Sia
$\mathbf{x} = (x_1, \dots, x_m)$ un campione estratto da una distribuzione
ignota $F$, e sia $\hat{\theta} = s(\mathbf{x})$ una statistica calcolata su
di esso. Se ne cerca la distribuzione campionaria, cioè la legge di
$\hat{\theta}$ al ripetersi dell'estrazione da $F$: da questa si ricavano
l'errore standard, gli intervalli di confidenza e i test.

Si noti che nella notazione consolidata del bootstrap due simboli hanno un
significato diverso da quello consueto nel machine learning: $\mathbf{x}$
indica l'intero campione, e non le caratteristiche di un singolo esempio,
mentre $\theta$ indica la quantità da stimare, e non i parametri di un
modello.

Per $\hat\theta = \bar{x}$ l'errore standard ha un'espressione esatta,
$\operatorname{se}(\bar{x}) = \sigma/\sqrt{m}$, che si stima con
$\hat\sigma/\sqrt{m}$; per il teorema del limite centrale, inoltre, la
distribuzione di $\bar{x}$ è asintoticamente normale. Per le statistiche non
lineari o non regolari (mediana, quantili, rapporti, coefficienti di
correlazione, AUC, differenza fra due metriche), invece, [la distribuzione
campionaria dipende da $F$ in un modo che non si può scrivere in forma
chiusa]{.pt-matita}. Il metodo delta ne fornisce un'approssimazione, ma
richiede che la statistica sia derivabile, e in ogni caso si ferma al primo
ordine.

Lo strumento precedente è il **jackknife** di Quenouille e Tukey, che
ricalcola la statistica togliendo un dato per volta, $\hat\theta_{(i)}$, e
stima l'errore standard con $\widehat{\operatorname{se}}_{\text{jack}} =
\sqrt{\tfrac{m-1}{m}\sum_i(\hat\theta_{(i)} - \hat\theta_{(\cdot)})^2}$, dove
$\hat\theta_{(\cdot)}$ è la media delle $m$ repliche. Sulla media ritrova
esattamente $\hat\sigma/\sqrt m$; sulla mediana, invece, fallisce, perché le
repliche assumono due soli valori e la stima dipende dalla sola differenza fra
due dati. Sui sessanta stipendi dell'esempio numerico, in particolare, vale
$549$, contro i $2061$ del bootstrap. Il difetto, inoltre, non si attenua con
più dati: il rapporto fra la stima e l'errore standard vero non converge a
$1$, ma a una variabile casuale esponenziale di media $1$
{cite}`efron1982jackknife`.

Questo limite era già noto quando Efron scrive, e nella sezione 3 del suo
articolo il confronto diventa uno degli argomenti a favore del nuovo metodo:
sulla stessa mediana, infatti, il bootstrap funziona.

`````

## Il campione come mondo in miniatura

L'idea di Efron è sostituire la distribuzione ignota $F$, da cui il campione
proviene, con la **distribuzione empirica** (*empirical distribution*)
$\hat F_m$ del campione stesso, che assegna probabilità $1/m$ a ciascuno degli
$m$ dati, e simulare nuovi campioni da questa. Ogni campione simulato si
ottiene quindi estraendo $m$ dati con reimmissione da quelli osservati.
Il passo è più audace di quanto sembri, perché usa il campione due volte: come
stima, e come mondo da cui estrarre i nuovi campioni.

`````{tab} Elementare

L'ideale sarebbe rifare l'indagine mille volte, ottenere mille mediane e
guardare quanto sono sparpagliate: quella dispersione direbbe quanto oscilla
la tua mediana. Non puoi farlo, perché hai un campione solo, e raccoglierne
altri novecentonovantanove vorrebbe dire rifare l'indagine da capo ogni volta.

Efron ragiona così: [il campione che hai in mano è la migliore fotografia che
esista del mondo da cui proviene]{.pt-matita}. Sessanta stipendi presi a caso,
infatti, somigliano al paese più di qualunque altra cosa tu abbia a
disposizione. Allora, invece di pescare mille campioni nuovi dal mondo, che è
impossibile, peschi mille campioni nuovi dalla fotografia.

Come si pesca da una fotografia di sessanta numeri un campione nuovo, sempre
di sessanta numeri? Si mettono i sessanta numeri in un'urna, se ne estrae uno
a caso, lo si annota e lo si rimette nell'urna, e l'operazione si ripete
sessanta volte: è l'estrazione con reimmissione. Il campione che si ottiene ha
sessanta numeri come l'originale, ma non è identico: qualche
numero è uscito due o tre volte, qualche altro non è uscito affatto. Di questo
campione si calcola la mediana, e poi si ricomincia, mille volte o diecimila:
serve soltanto il tempo di calcolo del computer.

Alla fine hai un mucchio di mediane. Non vengono da indagini vere, ma il modo
in cui sono sparpagliate è una stima attendibile di come lo sarebbero le
mediane di indagini vere.

Dal mucchio si ricava anche un intervallo, cioè due estremi da scrivere
accanto alla stima. Metti le mediane in ordine dalla più piccola alla più
grande e scarta il due e mezzo per cento più basso e il due e mezzo per cento
più alto: su mille mediane sono venticinque per parte. I due valori rimasti ai
bordi delimitano l'intervallo che promette di contenere la mediana vera
novantacinque volte su cento. Poiché i due estremi sono due percentili del
mucchio, questo intervallo si chiama **intervallo percentile** (*percentile
interval*).

L'immagine della fotografia spiega anche dove il metodo fallisce: una
fotografia non può mostrare le parti del mondo che non inquadra. Se il
campione è piccolo, o distorto (solo stipendi del Nord, solo clienti
soddisfatti), il bootstrap ricampiona la distorsione con la stessa cura con
cui ricampiona il resto, e restituisce un intervallo stretto e sbagliato. Il
bootstrap misura la variabilità dovuta al campionamento, non i difetti del
campione.

Il metodo può fallire anche con una buona fotografia, quando la stima dipende
dai valori al bordo del campione, cioè dai più grandi o dai più piccoli: è il
caso del massimo.

`````

`````{tab} Superiore

[Si sostituisce la distribuzione ignota $F$ con la distribuzione empirica
$\hat{F}_m$, che assegna massa $1/m$ a ciascun dato osservato]{.pt-matita}.
Un campione bootstrap $\mathbf{x}^*$ è un campione di numerosità $m$ estratto
da $\hat{F}_m$, cioè estratto **con reimmissione** (*with replacement*) dai
dati. Si chiama **distribuzione bootstrap** la distribuzione di
$\hat\theta^* = s(\mathbf{x}^*)$ al variare dell'estrazione.

Il principio su cui si regge il metodo è la sostituzione

$$
\underbrace{\hat\theta - \theta(F)}_{\text{ignota}}
\qquad\longleftrightarrow\qquad
\underbrace{\hat\theta^* - \hat\theta}_{\text{simulabile}} ,
$$

giustificata dal fatto che $\hat{F}_m \to F$ (teorema di Glivenko–Cantelli) e
che, per statistiche abbastanza regolari, la legge dello scarto normalizzato
$\sqrt m\,(\hat\theta - \theta(F))$ dipende con continuità da $F$. Ne segue
che la sua copia bootstrap $\sqrt m\,(\hat\theta^* - \hat\theta)$, calcolata
sotto $\hat F_m$, ha la stessa legge limite {cite}`bickel1981some`. Per la
media e per le funzioni lisce di medie basta un momento secondo finito (se la
varianza è infinita, il bootstrap della media non è consistente); per i
quantili interni, nei punti in cui $F$ ha densità positiva, basta che $\theta$
sia differenziabile secondo Hadamard in $F$. Il massimo non gode di nessuna
delle due garanzie.

L'errore standard si stima con la deviazione standard delle $B$ repliche
bootstrap,

$$
\widehat{\operatorname{se}} = \sqrt{\frac{1}{B-1}\sum_{b=1}^{B}
\bigl(\hat\theta^{*}_{b} - \bar{\theta^{*}}\bigr)^2},
$$

e la sostituzione, applicata alla lettera, fornisce l'intervallo *basic*.

Con probabilità $1-2\alpha$, infatti, lo scarto simulato $\hat\theta^* -
\hat\theta$ cade fra $\hat\theta^{*}_{(\alpha)} - \hat\theta$ e
$\hat\theta^{*}_{(1-\alpha)} - \hat\theta$. Per il principio di sostituzione
lo stesso vale per lo scarto ignoto $\hat\theta - \theta$, e ne segue che
$\theta$ cade nell'intervallo $[\,2\hat\theta - \hat\theta^{*}_{(1-\alpha)},\
2\hat\theta - \hat\theta^{*}_{(\alpha)}\,]$, i cui estremi sono i quantili
ribaltati attorno alla stima.

L'intervallo **percentile** al livello $1-2\alpha$, invece, usa i quantili
senza ribaltarli, $[\hat\theta^{*}_{(\alpha)},\, \hat\theta^{*}_{(1-\alpha)}]$.
I due intervalli coincidono quando la distribuzione bootstrap è simmetrica
attorno a $\hat\theta$, ma il percentile si giustifica con un argomento
diverso: l'esistenza di una trasformazione monotona che renda
simmetrica la statistica. Sui sessanta stipendi, ad esempio, il *basic* e il
percentile danno per la mediana rispettivamente $[25\,678;\ 32\,844]$ e
$[25\,720;\ 32\,885]$.

Restano due avvertenze, e la prima riguarda $B$, che conta le simulazioni e
non gli esempi del campione: aumentarlo ha soltanto un costo di calcolo. Per
stimare un errore standard basta $B = 200$, per i quantili di un intervallo ne
servono almeno $1000$, e $10\,000$ sono una scelta prudente.

La seconda avvertenza è che l'intervallo percentile è il più semplice, ma non
sempre il migliore. Per le statistiche che sono funzioni lisce di medie (la
media stessa, un rapporto, una correlazione) ciascuno dei suoi estremi ha un
errore di copertura di ordine $m^{-1/2}$, e con statistiche distorte o
asimmetriche l'intervallo sotto-copre, cioè contiene il valore vero meno
spesso del livello nominale. L'intervallo $\mathrm{BCa}$ (*bias-corrected and
accelerated*) {cite}`efron1987better` usa gli stessi quantili bootstrap, ma ne
sposta i livelli:

$$
\alpha_{1,2} = \Phi\!\Bigl(\hat z_0 + \frac{\hat z_0 + z}{1 - \hat a\,(\hat z_0 + z)}\Bigr),
\qquad z = z_{\alpha},\ z_{1-\alpha},
$$

dove $\Phi$ è la funzione di ripartizione della normale standard,
$z_\alpha = \Phi^{-1}(\alpha)$, la quantità
$\hat z_0 = \Phi^{-1}\bigl(\#\{b : \hat\theta^*_b < \hat\theta\}/B\bigr)$
misura la distorsione mediana e l'accelerazione $\hat a$ si stima con il
jackknife; per $\hat z_0 = \hat a = 0$ si ritrova l'intervallo percentile.
Sempre per le statistiche lisce, con questa correzione l'errore di ciascun
estremo scende all'ordine $m^{-1}$; lo stesso ordine si ottiene con il
$t$-bootstrap, che richiede in più una stima dell'errore standard all'interno
di ogni replica {cite}`diciccio1996bootstrap`.

La mediana, però, non è liscia in $F$, e su di lei sbaglia anche il jackknife
con cui si stima $\hat a$. Su dati simulati, dove il valore vero è noto, la
copertura si può misurare direttamente, e una prova di questo tipo mostra che
in questo caso la correzione non porta alcun vantaggio: il $\mathrm{BCa}$
copre come il percentile, e l'intervallo *basic* copre molto meno. Sul
massimo, invece, nessuna correzione è efficace, perché la distribuzione
bootstrap non converge a quella vera {cite}`bickel1981some`; il rimedio è
ricampionare $r$ punti invece di $m$, con $r \to \infty$ e $r/m \to 0$.

Tutto questo presuppone che il campione sia estratto i.i.d. dalla $F$ che
interessa. Se è stato raccolto da un'altra popolazione, $\hat F_m$ stima
quest'ultima: il bootstrap misura con precisione la variabilità della stima,
ma attorno al parametro di quella popolazione, e non di quella che interessa.

`````

Il ricampionamento con reimmissione è la stessa tecnica con cui il
{doc}`bagging <alberi-ensemble>` costruisce molti dataset diversi a partire da
uno solo. Cambia lo scopo: il bagging addestra su ciascun campione un modello
e poi fa votare i modelli, mentre qui i campioni servono a misurare quanto
oscilla una stima. Nella sezione sugli ensemble è già stata calcolata anche la
quota di esempi che restano fuori da ciascun campione, poco più di un terzo; la
quota complementare, cioè quella degli esempi che entrano nel campione,
spiegherà perché il bootstrap fallisce sul massimo.

## Il calcolo, su sessanta stipendi

Consideriamo sessanta stipendi generati artificialmente, con la coda a destra
tipica dei redditi reali. Con diecimila ricampionamenti si ottengono diecimila
mediane, e da queste si ricavano due risultati: l'errore standard, che è la
deviazione standard delle diecimila mediane, e l’**intervallo**, formato dai
due estremi che promettono di contenere la mediana vera nel $95\%$ dei casi.

Il programma ripete poi lo stesso calcolo sulla media, per la quale esiste
anche la formula di due secoli fa: in questo modo si ha un riferimento noto
con cui confrontare i risultati. Stampa infine due termini di paragone:
l'intervallo *basic*, che ribalta attorno alla stima i quantili delle
diecimila mediane, e il jackknife.

```python
import numpy as np

rng = np.random.default_rng(0)
# sessanta stipendi, con la coda a destra che hanno i redditi veri
campione = np.round(np.exp(rng.normal(np.log(28_000), 0.45, 60)))

def bootstrap(dati, stima, iterazioni=10_000, seme=0):
    """La stima calcolata su `iterazioni` ricampionamenti con reimmissione."""
    r = np.random.default_rng(seme)
    idx = r.integers(0, len(dati), (iterazioni, len(dati)))
    return stima(dati[idx], axis=1)

for nome, f in (("mediana", np.median), ("media", np.mean)):
    d = bootstrap(campione, f)
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"{nome:8s} = {f(campione):9.0f}   intervallo 95%: [{lo:.0f}, {hi:.0f}]"
          f"   errore standard {d.std():.0f}")

# l'intervallo basic per la mediana, e il bersaglio del bootstrap della media
med = np.median(campione)
d = bootstrap(campione, np.median)
lo, hi = np.percentile(d, [2.5, 97.5])
print(f"\nintervallo basic per la mediana: [{2*med-hi:.0f}, {2*med-lo:.0f}]")
print(f"errore standard della media con divisore m: "
      f"{campione.std() / np.sqrt(len(campione)):.0f}")

# per la media la formula esiste: errore standard = s / radice di m
s = campione.std(ddof=1) / np.sqrt(len(campione))
print(f"\nformula per la media: errore standard {s:.0f}, "
      f"intervallo [{campione.mean()-1.96*s:.0f}, {campione.mean()+1.96*s:.0f}]")

# il jackknife: la statistica ricalcolata togliendo un dato per volta
for nome, f in (("mediana", np.median), ("media", np.mean)):
    rep = np.array([f(np.delete(campione, i)) for i in range(len(campione))])
    se = np.sqrt((len(rep) - 1) / len(rep) * np.sum((rep - rep.mean()) ** 2))
    print(f"jackknife, {nome:8s}: errore standard {se:.0f}, "
          f"{len(np.unique(rep))} valori distinti fra le {len(rep)} repliche")
```

```text
mediana  =     29282   intervallo 95%: [25720, 32885]   errore standard 2061
media    =     31425   intervallo 95%: [28219, 34806]   errore standard 1675

intervallo basic per la mediana: [25678, 32844]
errore standard della media con divisore m: 1652

formula per la media: errore standard 1666, intervallo [28159, 34691]
jackknife, mediana : errore standard 549, 2 valori distinti fra le 60 repliche
jackknife, media   : errore standard 1666, 60 valori distinti fra le 60 repliche
```

Le righe della media e della formula servono a controllare il programma. Sulla
media la risposta è nota, e il bootstrap dà $1675$ contro i $1666$ della
formula, con una differenza relativa di circa il mezzo per cento.

Che i due valori vadano d'accordo, però, è garantito in partenza, perché sulla
media il bootstrap riproduce la formula per costruzione. Il valore a cui tende
è l'errore standard calcolato con divisore $m$ (la riga che stampa $1652$),
mentre la formula usa $m-1$. Il resto della differenza è dovuto alla
variabilità casuale delle diecimila simulazioni, che con un altro seme sposta
la cifra di qualche decina. Questo confronto, quindi, non dice se il bootstrap
funzioni anche sulla mediana, dove una formula non c'è e il bootstrap dà
$2061$: a dirlo sono la teoria {cite}`efron1979bootstrap` e una prova di
copertura dell'intervallo.

[Le due righe del jackknife mostrano perché serviva il bootstrap]{.pt-matita}.
Il jackknife ritrova alla lettera la formula della media ($1666$), ma sulla
mediana si ferma a $549$, un quarto del valore del bootstrap, perché fra le
sue sessanta repliche ci sono due soli valori distinti.

La mediana ($29\,282$) è più bassa della media ($31\,425$), come accade di
solito con stipendi e prezzi delle case, che hanno la coda a destra: pochi
valori altissimi fanno salire la media e non spostano la mediana.

```{figure} ../figures/bootstrap-si-accumula.svg
:name: fig-bootstrap-accumula
:alt: "A sinistra i 60 stipendi del campione, sempre gli stessi, disposti in colonnine lungo un asse orizzontale. A ogni scatto alcuni di essi si accendono in terracotta perché sono stati pescati, e diventano più grandi se pescati più volte, mentre quelli rimasti fuori restano pallidi: è il ricampionamento con reimmissione. A destra un istogramma cresce di scatto in scatto, una barra per ogni mediana calcolata, da una sola pescata fino a 10.000 pescate, e prende una forma a campana stretta e quasi simmetrica. Alla fine compare sotto l'istogramma l'intervallo al 95 per cento, da 25720 a 32885, che è la risposta cercata: quanto balla la mediana."
:width: 100%

Il ricampionamento in movimento. A sinistra il campione, che non cambia mai; a
ogni ricampionamento alcuni dei suoi punti vengono estratti (in terracotta, più
grossi se estratti più volte) e altri restano fuori. A destra la mediana di
ciascun ricampionamento si aggiunge alle precedenti, e l'istogramma che ne
risulta è la risposta: da un campione solo, una distribuzione.
```

La {numref}`fig-bootstrap-accumula` mostra che il campione resta sempre lo
stesso: la variabilità che si vede a destra non viene da dati nuovi, ma dalla
scelta casuale di quali dei sessanta stipendi considerare a ogni
ricampionamento. Detto così, il metodo può sembrare un imbroglio, e per
togliere il sospetto bisogna verificare se l'intervallo mantiene ciò che
promette.

### Ma quell'intervallo è davvero al 95%?

Un intervallo di confidenza al $95\%$ fa una promessa precisa e verificabile:
se si ripete tutto l'esperimento molte volte, il valore vero deve cadere
dentro l'intervallo nel $95\%$ dei casi. La frequenza con cui l'intervallo
contiene il valore vero si chiama **copertura** (*coverage*). In questo caso
siamo noi a generare i dati, quindi conosciamo il valore vero e possiamo
controllare la promessa.

```python
import numpy as np

MU, SIGMA, M, PROVE = np.log(28_000), 0.45, 60, 20_000
VERA = np.exp(MU)          # per una distribuzione log-normale la mediana e' exp(mu)

rng = np.random.default_rng(0)
dentro = 0
for k in range(PROVE):
    c = np.exp(rng.normal(MU, SIGMA, M))          # un'indagine nuova, da capo
    d = bootstrap(c, np.median, iterazioni=1000, seme=k)
    lo, hi = np.percentile(d, [2.5, 97.5])
    dentro += lo <= VERA <= hi

quota = dentro / PROVE
# anche questa percentuale e' una stima, e balla: ecco entro quali estremi
margine = 1.96 * np.sqrt(quota * (1 - quota) / PROVE)
print(f"mediana vera: {VERA:.0f}")
print(f"l'intervallo la contiene {dentro} volte su {PROVE}: {quota:.2%}")
print(f"margine di queste {PROVE} prove: da {quota-margine:.2%} "
      f"a {quota+margine:.2%}")
```

```text
mediana vera: 28000
l'intervallo la contiene 18906 volte su 20000: 94.53%
margine di queste 20000 prove: da 94.21% a 94.85%
```

Il confronto fra il $94{,}53\%$ e il $95\%$ promesso risponde a due domande. La
prima è se il metodo funzioni, e la risposta è sì, almeno in questo caso: un
metodo che non funzionasse darebbe valori come $70\%$ o $99\%$, e non un
numero a mezzo punto dal valore promesso.

La seconda domanda è se il metodo sia esatto, e la risposta è no; per darla,
però, serve il margine. Anche il $94{,}53\%$ è una stima, ottenuta da ventimila
prove e non da infinite, quindi a sua volta oscilla, fra
$94{,}21\%$ e $94{,}85\%$. Questo margine è l'intervallo di Wald (la stima, più
o meno $1{,}96$ errori standard) della {doc}`sezione sugli intervalli di
confidenza </Matematica/probabilita-statistica>`, applicato a $18\,906$
successi su $20\,000$. Poiché il $95\%$ promesso resta fuori da
quell'intervallo, l'esperimento rileva una **sotto-copertura**: l'intervallo
contiene il valore vero leggermente meno spesso di quanto promette.

Le prove devono essere tante perché lo scarto da misurare, meno di mezzo
punto, è piccolo. Con quattromila prove, ad esempio, il margine sarebbe di
circa sette decimi di punto per parte, più largo dello scarto stesso, e il
verdetto cambierebbe da un seme all'altro. In generale, quando un confronto
dipende da pochi decimi di punto, prima di decidere quante cifre stampare
bisogna assicurarsi che il margine sia più stretto di quei decimi.

La sotto-copertura è un difetto documentato dell'intervallo percentile, che
con campioni piccoli e distribuzioni asimmetriche sotto-copre di poco, ma in
modo sistematico {cite}`diciccio1996bootstrap`. Le sue varianti sono
l'intervallo *basic*, che ribalta i quantili attorno alla stima, e il
$\mathrm{BCa}$, che ne corregge i livelli. Le tre versioni si possono mettere
alla prova sullo stesso esperimento, e `scipy.stats.bootstrap` le calcola
tutte. Per ciascun metodo bastano meno prove, perché le differenze da
osservare sono più grandi e un margine più largo non le nasconde.

```python
from scipy.stats import bootstrap as boot_scipy

PROVE = 2000
rng = np.random.default_rng(1)
dentro = {"percentile": 0, "basic": 0, "BCa": 0}
for k in range(PROVE):
    c = np.exp(rng.normal(MU, SIGMA, M))
    for metodo in dentro:
        ci = boot_scipy((c,), np.median, n_resamples=1000, method=metodo,
                        random_state=k).confidence_interval
        dentro[metodo] += ci.low <= VERA <= ci.high

for metodo, n in dentro.items():
    q = n / PROVE
    print(f"{metodo:10s}: {n} su {PROVE}, {q:.1%} "
          f"(±{1.96 * np.sqrt(q * (1 - q) / PROVE):.1%})")
```

```text
percentile: 1880 su 2000, 94.0% (±1.0%)
basic     : 1745 su 2000, 87.2% (±1.5%)
BCa       : 1878 su 2000, 93.9% (±1.0%)
```

Il $\mathrm{BCa}$ copre come il percentile, mentre l'intervallo *basic* resta
sotto di quasi sette punti. Su questa mediana, quindi, [la correzione non ha
portato niente]{.pt-matita}: le sue garanzie sull'errore valgono per le
statistiche lisce, cioè quelle che dipendono in modo regolare dalle medie dei
dati, come la media o un coefficiente di regressione. È su queste statistiche
che la correzione dà un vantaggio, mentre per la mediana basta il percentile,
che si scrive in quattro righe.

## Dove si rompe, e perché è lo stesso calcolo del bagging

Di un metodo che sembra ottenere un risultato dal nulla bisogna conoscere
anche i casi in cui non funziona, altrimenti non si sa fin dove ci si possa
fidare. L'esempio classico è il massimo.

```python
import numpy as np

rng = np.random.default_rng(7)
c = np.exp(rng.normal(np.log(28_000), 0.45, 60))

for nome, f in (("massimo", np.max), ("mediana", np.median)):
    d = bootstrap(c, f, iterazioni=10_000)
    print(f"{nome:8s}: {len(np.unique(d)):4d} valori distinti su 10000 ricampionamenti")

d = bootstrap(c, np.max, iterazioni=10_000)
print(f"\nil massimo del campione vale {c.max():.0f}")
print(f"quota di ricampionamenti che ridanno esattamente quel valore: {(d == c.max()).mean():.3f}")
print(f"1 - (1 - 1/m)^m con m=60 vale                               : {1-(1-1/60)**60:.3f}")
```

```text
massimo :    9 valori distinti su 10000 ricampionamenti
mediana :  160 valori distinti su 10000 ricampionamenti

il massimo del campione vale 68882
quota di ricampionamenti che ridanno esattamente quel valore: 0.631
1 - (1 - 1/m)^m con m=60 vale                               : 0.635
```

Su diecimila ricampionamenti il massimo assume soltanto nove valori distinti,
e in quasi due casi su tre coincide con il massimo del campione. Nessun
ricampionamento può superare quel valore, perché è formato da dati del
campione: da quel lato l'intervallo è bloccato. Dall'altro lato il massimo può
soltanto scendere ai valori più alti del campione: il secondo, il terzo, il
quarto. La distribuzione bootstrap è quindi discreta e concentrata su pochi
valori, mentre la distribuzione del massimo è continua e può superare il
massimo osservato.

Lo $0{,}631$ contato sui diecimila ricampionamenti e lo $0{,}635$ che la
formula dà per $m = 60$ coincidono, a meno delle fluttuazioni casuali. La
formula è quella della sezione {doc}`Alberi e metodi ensemble
<alberi-ensemble>`, letta al contrario. Là la probabilità che un esempio
restasse fuori da un campione bootstrap era $(1-1/m)^m \approx 0{,}37$, e quel
terzo di esempi serviva a misurare l'errore. Qui il complemento,
$1-(1-1/m)^m$, è la probabilità che un dato compaia nel ricampionamento: il
massimo del campione compare quindi in quasi due ricampionamenti su tre, e
ciascuno di questi restituisce lo stesso valore.

Da qui si ricava una regola pratica: [il bootstrap funziona per le statistiche
che cambiano poco quando cambia un po’ la distribuzione dei dati]{.pt-matita}
(medie di dati con varianza finita, mediane e altri quantili interni,
coefficienti di un modello, metriche), e fallisce per quelle che dipendono dai
valori al bordo dei dati (il massimo, il minimo, i quantili estremi). La
mediana di sessanta valori dipende da due soli dati, eppure il bootstrap
funziona, perché quei due dati stanno al centro del campione e non sul bordo.

Il bootstrap può fallire anche in altri due modi, più insidiosi, perché il
calcolo produce comunque un risultato, e il risultato sembra buono.

- Dati che non sono indipendenti. Il ricampionamento tratta i dati come
  palline in un'urna, tutte intercambiabili, ma in una serie
  temporale i dati non lo sono: la temperatura di oggi somiglia a quella di
  ieri, e mescolando le palline si distrugge la struttura temporale che
  lega i dati fra loro. Con l'autocorrelazione positiva, che è il caso tipico,
  l'intervallo risulta troppo stretto, e promette una precisione che la stima
  non ha. Il rimedio si chiama **block bootstrap**, e ricampiona interi tratti
  della serie invece dei singoli valori; la {doc}`sezione sulla validazione
  delle serie temporali </SerieTemporali/validazione-e-feature>` spiega perché
  quei dati vadano trattati a parte.
- Un campione raccolto male: il bootstrap ne misura la variabilità ma non la
  distorsione, e restituisce un intervallo stretto attorno al valore
  sbagliato.

## A che serve, quando si valuta un modello

Nella valutazione dei modelli il bootstrap trova un'applicazione immediata.
Un'accuratezza dell’$87\%$ misurata su duecento esempi di test e una misurata
su ventimila si scrivono allo stesso modo, ma la prima è molto meno affidabile
della seconda.

Per un'accuratezza, che è una proporzione, il margine si ricava già dalla
formula delle proporzioni. Per l'AUC, l'F1 o qualunque altra metrica che non
sia una media di zeri e uno, invece, il margine viene dal bootstrap sul
test set: si ricampionano con reimmissione gli esempi di test, si ricalcola
ogni volta la metrica e se ne guardano i percentili.

[Per confrontare due modelli, però, i due intervalli separati non
bastano]{.pt-matita}. Lo spiega già la {doc}`sezione sugli intervalli di
confidenza </Matematica/probabilita-statistica>`: due margini messi uno
accanto all'altro sono prudenti per costruzione, e possono nascondere
differenze reali. Per decidere basta una riga di codice in più: si
ricampionano gli *stessi* esempi per tutti e due i modelli (il bootstrap
**appaiato**, *paired bootstrap*) e si guarda la distribuzione della
*differenza* fra le due metriche. Se lo zero resta fuori dall'intervallo
della differenza, la differenza c'è.
Ecco il confronto fra la foresta casuale della sezione sugli ensemble e una
regressione logistica, sullo stesso test:

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=3000, n_features=20, n_informative=8,
                           class_sep=0.7, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)
foresta = RandomForestClassifier(n_estimators=200, random_state=0)
foresta.fit(X_tr, y_tr)
logistica = LogisticRegression().fit(X_tr, y_tr)
giusto_a = foresta.predict(X_te) == y_te
giusto_b = logistica.predict(X_te) == y_te

# gli STESSI indici ricampionati per tutti e due i modelli
idx = np.random.default_rng(0).integers(0, len(y_te), (10_000, len(y_te)))
acc_a, acc_b = giusto_a[idx].mean(1), giusto_b[idx].mean(1)
for nome, d in (("foresta", acc_a), ("logistica", acc_b),
                ("differenza", acc_a - acc_b)):
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"{nome:10s}: [{lo:.3f}, {hi:.3f}]")
```

```text
foresta   : [0.873, 0.913]
logistica : [0.831, 0.877]
differenza: [0.019, 0.059]
```

I due intervalli separati si sovrappongono, e messi uno accanto all'altro non
permetterebbero di decidere. Quello della differenza, calcolato sugli stessi
esempi, sta invece tutto sopra lo zero: la foresta è quindi migliore, di una
quantità compresa fra $1{,}9$ e $5{,}9$ punti. Qui la metrica è
l'accuratezza, e la differenza si legge direttamente in punti; con un'altra
metrica cambia solo la riga che la calcola sugli esempi ricampionati.

Lo stesso vale per le classifiche pubblicate: due sistemi separati da mezzo
punto su un test da mille esempi, quasi sempre, non si possono distinguere.
Questo non vuol dire che siano equivalenti, ma che quel test non basta a
separarli.

Un uso da evitare è la stima dell'errore di previsione che si ottiene
addestrando il modello su un campione bootstrap e valutandolo sui dati
originali. Il campione bootstrap contiene infatti in media il $63{,}2\%$ degli
esempi originali, quindi il modello viene valutato in buona parte su dati che
ha già visto, e la stima risulta ottimistica. Per correggerla si contano
soltanto gli esempi rimasti fuori da ciascun campione (l’*out-of-bag* del
bagging), oppure si usa lo stimatore $.632$, che corregge la distorsione della
stima *out-of-bag* {cite}`hastie2009elements`.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Una stima è un numero, e un numero isolato non dice quanto oscilla. Per la
  media una formula esiste da due secoli (e per un'accuratezza, che è una
  media di zeri e uno, basta la sua versione per le proporzioni); per la
  mediana, per l'AUC di un modello, per un rapporto, la formula non c'è.
- Il bootstrap ricampiona i dati che hai, con reimmissione e nella stessa
  quantità, mille volte, e guarda quanto la stima si sparpaglia fra i mille
  campioni. Fra i modi di rispondere senza raccogliere altri dati, è il metodo
  che funziona anche dove il jackknife fallisce.
- Sulla media il bootstrap dà $1675$ e la formula $1666$, e il confronto
  serve a controllare il programma. Sulla mediana, dove la formula non c'è, il
  bootstrap si controlla contando quante volte il suo intervallo contiene il
  valore vero.
- La promessa di un intervallo al $95\%$ si può misurare, e su ventimila prove
  la copertura è del $94{,}53\%$. Anche questo numero ha il suo margine (da
  $94{,}21$ a $94{,}85$), e il $95\%$ ne resta fuori: il metodo funziona, ma
  copre leggermente meno di quanto promette. Con poche prove il margine
  sarebbe largo quanto lo scarto, e il verdetto dipenderebbe dal caso.
- Il bootstrap non funziona per il massimo: diecimila ricampionamenti danno
  nove valori distinti, perché il massimo di un ricampionamento non può
  superare quello del campione, e lo ritrova in circa due casi su tre. Lo
  stesso vale per il minimo e per le altre statistiche di bordo.
- Il campione è una fotografia, e una fotografia non mostra le parti del
  mondo che non inquadra: su dati raccolti male il bootstrap dà un intervallo
  stretto attorno al valore sbagliato, e il pericolo sta proprio nella sua
  strettezza, che lo fa sembrare preciso.
- Per stabilire se un modello è migliore di un altro si ricampionano gli
  stessi esempi di test per tutti e due e si guarda la differenza: se lo zero
  resta fuori dal suo intervallo, la differenza c'è.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Il bootstrap stima la distribuzione campionaria di
  $\hat\theta = s(\mathbf{x})$ sostituendo a $F$ la distribuzione empirica
  $\hat{F}_m$ e simulando: si estraggono campioni di numerosità $m$ con
  reimmissione, e su ciascuno si ricalcola la statistica
  {cite}`efron1979bootstrap`.
- L'errore standard è la deviazione standard delle $B$ repliche; l'intervallo
  percentile è delimitato dai quantili empirici. Per un errore standard
  bastano $B \approx 200$ repliche, per i quantili ne servono $\ge 1000$.
- Il jackknife ricalcola la statistica togliendo un dato per volta: sulla
  media ritrova $\hat\sigma/\sqrt m$, sulla mediana è inconsistente ($549$
  contro i $2061$ del bootstrap, con due soli valori distinti fra le sessanta
  repliche).
- L'intervallo percentile sotto-copre con statistiche distorte o asimmetriche:
  $94{,}53\%$ contro il $95\%$ nominale su $20\,000$ prove, con intervallo
  Monte Carlo $[94{,}21;\ 94{,}85]$; con un quinto delle prove il margine
  sarebbe largo quanto lo scarto da misurare, e il verdetto dipenderebbe dal
  seme. Gli ordini dell'errore di copertura ($m^{-1/2}$ per il percentile,
  $m^{-1}$ per $\mathrm{BCa}$ e $t$-bootstrap) valgono per le funzioni lisce
  di medie: sulla mediana il $\mathrm{BCa}$ copre come il percentile
  ($93{,}9\%$ contro $94{,}0\%$), mentre l'intervallo *basic* copre molto meno
  ($87{,}2\%$).
- Condizioni di validità: statistica regolare in $F$ (medie e funzioni lisce
  di medie, con varianza finita; quantili interni, differenziabili secondo
  Hadamard) e dati i.i.d. dalla $F$ che interessa. Il metodo fallisce per le
  statistiche di bordo (massimo, minimo: distribuzione bootstrap degenere, $9$
  valori distinti su $10^4$ repliche) e per i dati dipendenti (nelle serie
  temporali con autocorrelazione positiva gli intervalli risultano troppo
  stretti, e serve il *block bootstrap*).
- La probabilità che un dato compaia in un campione bootstrap è
  $1 - (1-1/m)^m \to 1 - e^{-1} \approx 0{,}632$: è lo stesso calcolo che nel
  bagging produce il terzo di esempi *out-of-bag*, e qui spiega perché il
  bootstrap del massimo non funziona.
- Uso nel machine learning: intervalli attorno a una metrica misurata su un
  test set finito, e confronto fra due modelli. Il confronto si fa sul
  bootstrap appaiato della differenza (stessi indici per i due modelli), e non
  accostando due intervalli marginali, procedura prudente per costruzione.
```

`````

Il bootstrap associa a ogni metrica la sua incertezza e, nella forma
appaiata, dice se la differenza fra due modelli è reale: servirà in ogni
confronto di questo tipo. Le {doc}`macchine a vettori di
supporto <svm>` pongono una domanda diversa: invece di valutare un modello già
addestrato, cercano il confine che lascia il margine più largo fra le classi,
e la risposta viene da un ragionamento geometrico.
