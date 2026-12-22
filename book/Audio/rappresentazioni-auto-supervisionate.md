---
titolo_ricerca: "Audio auto-supervisionato: wav2vec 2.0 e HuBERT"
descrizione: "Come imparare dal suono senza trascrizioni: wav2vec 2.0 maschera
  parti dell'audio, HuBERT si genera le etichette da solo. E a che cosa
  servono."
---
# Imparare dal suono senza etichette

Chi trascrive migliaia di ore di audio? Per insegnare a una macchina a
riconoscere il parlato servono coppie formate da una registrazione e dal suo
testo, e a scrivere il testo è una persona, che ascolta l'audio e lo batte a
tastiera. Il lavoro è lento e costoso, e per molte lingue del mondo queste
trascrizioni semplicemente non esistono. L'audio *non* etichettato, invece, è
disponibile in quantità enormi: podcast, audiolibri, video, archivi
radiofonici, registrazioni di ogni tipo, che nessuno ha mai trascritto.

Lasciare inutilizzato tutto questo audio è uno spreco evidente. Che cosa
succederebbe se la macchina imparasse la struttura del suono ascoltando quelle
registrazioni grezze, e se poi usassimo ciò che ha imparato per i compiti che
ci interessano davvero (riconoscere il parlato, classificare suoni, generare
musica) con *poche* etichette? È l'idea
dell’**apprendimento auto-supervisionato** (*self-supervised*).

Ciò che la macchina impara in questo modo prende la forma di una
*rappresentazione*: il vettore $\mathbf{c}_t$ con cui il modello descrive un
breve tratto di suono. Il vettore contiene qualche centinaio di numeri, e il
modello ne produce uno ogni venti millesimi di secondo, cioè cinquanta per ogni
secondo di audio. A stabilire questi numeri è l'addestramento: nessuno li ha
scritti a mano, e nessuno saprebbe interpretarli uno per uno.

Ogni vettore si può vedere come un punto in uno spazio con qualche centinaio di
dimensioni, una per ciascun numero. Una rappresentazione è *migliore* di
un'altra quando mette vicini i frammenti che hanno un suono simile e lontani
quelli che suonano diversi: in una buona rappresentazione le «s» occupano una
regione dello spazio, le «a» un'altra, i colpi di tamburo un'altra ancora.

Per stabilire in pratica quanto è buona una rappresentazione si usa il
*sondaggio lineare*, già incontrato in {doc}`Imparare a
vedere senza etichette </VisioneArtificiale/senza-etichette>` e qui applicato
al suono. Si congela la rappresentazione, cioè non la si modifica più, e sopra
di essa si addestra un classificatore lineare, che separa le classi con un
confine piatto. Se le classi che interessano («che vocale è?», «che strumento
sta suonando?») si lasciano separare in questo modo, la rappresentazione
contiene già quell'informazione, in una forma pronta all'uso.

Anche lo spettrogramma (e con lui la scala mel e gli MFCC) della
sezione {doc}`Dal suono
alle feature
</Audio/dal-suono-alle-feature>` era una rappresentazione, ma l'avevamo
progettata noi, mentre qui è il modello a costruirla.

Nel testo scritto un passaggio simile è già avvenuto, e serve da precedente.
All'inizio ogni parola aveva un vettore fisso, identico in qualunque frase:
sono i *word embedding*, come word2vec e i metodi simili, visti in
[Rappresentare il testo](../NaturalLanguageProcessing/rappresentare-testo.md).
In seguito si è passati a vettori che cambiano con la frase in cui la parola
compare, così che la «pesca» del contadino e la «pesca» del pescatore non siano
più la stessa cosa. È il salto compiuto dai grandi modelli pre-addestrati come
BERT. Nell'audio lo stesso salto è avvenuto fra il 2018 e il 2020: la
*Contrastive Predictive Coding* {cite}`oord2018representation` ha fornito la
funzione di perdita, wav2vec {cite}`schneider2019wav2vec` l'ha applicata al
riconoscimento del parlato, e wav2vec 2.0 ha aggiunto il mascheramento e le
unità discrete.

## Il problema delle etichette

Per trascrivere un'ora di parlato un trascrittore impiega diverse ore di
lavoro, e le ore di parlato trascritto che servirebbero sono migliaia. Per una
lingua parlata da poche persone, poi, quel lavoro non l'ha mai fatto nessuno,
e nessuno lo farà. Le etichette, cioè le risposte giuste che una persona
scrive accanto a ogni esempio, sono quindi il fattore che limita tutto il
resto.

[La soluzione consiste nel dividere l'apprendimento in due
fasi]{.pt-matita}. La prima è il *pre-addestramento* (*pretraining*): una fase
lunga, su una grande quantità di audio privo di trascrizioni, con un obiettivo
costruito a partire dai dati stessi. Segue il *fine-tuning*, una breve
rifinitura sul compito che interessa, con le poche etichette disponibili. È la
stessa procedura dei modelli linguistici del {doc}`capitolo sui Transformer
</Transformers/overview>` e del *transfer learning* nella visione artificiale.
La fase costosa è la prima: la versione grande di wav2vec 2.0, il modello che
segue, ha occupato 128 GPU per più di due giorni, e per più di cinque giorni
quando è stata addestrata sulla raccolta di audio più grande fra quelle
dell'articolo {cite}`baevski2020wav2vec`. Il suo risultato, però, si riusa per
un compito dopo l'altro.

`````{tab} Elementare

Un bambino impara i suoni della sua lingua molto prima che qualcuno gli
insegni a scrivere. Ascoltando chi gli parla, si accorge che certi suoni
ritornano, che alcune combinazioni sono possibili e altre no, che «pa» e «ba»
sono suoni diversi, e scopre tutto questo *senza* che nessuno gli abbia mai
mostrato come si scrivono. Quando poi va a scuola e impara l'alfabeto, parte
avvantaggiato, perché il suo orecchio ha già fatto metà del lavoro.

L'auto-supervisione fa lo stesso con una macchina. Prima le facciamo
ascoltare montagne di audio senza dirle mai «qui c'è scritto così», e la
macchina impara da sola la struttura del suono. Solo dopo le mostriamo poche
ore di audio trascritto, che le servono per collegare quella struttura alle
parole. Il vantaggio è che servono molte meno etichette, che sono la parte
costosa, perché la macchina ha già fatto da sola il grosso del lavoro, cioè
capire *com'è fatto* il parlato.

`````

`````{tab} Superiore

Formalmente disponiamo di un grande insieme di audio non etichettato
$\mathcal{D}_U$ (decine di migliaia di ore) e di un piccolo insieme etichettato
$\mathcal{D}_L = \{(\mathbf{x}^{(i)}, \mathbf{y}^{(i)})\}$, con
$|\mathcal{D}_L| \ll |\mathcal{D}_U|$; il simbolo $\mathcal{L}$ resta riservato
alle funzioni di perdita. Il pre-addestramento ottimizza su $\mathcal{D}_U$ un
obiettivo che non richiede $\mathbf{y}$, cioè un compito costruito a partire
dai dati stessi, detto compito pretesto (*pretext task*). Lo scopo è apprendere
un encoder $F_\theta$ che trasforma la forma d'onda in rappresentazioni
contestuali. La lettera è maiuscola perché indica l'intera catena: nella
trattazione di wav2vec 2.0 la minuscola $f$ indicherà il solo stadio
convoluzionale.

Il fine-tuning aggiunge sopra $F_\theta$ una testa leggera e la addestra su
$\mathcal{D}_L$. Per il riconoscimento vocale la testa è tipicamente uno strato
con perdita CTC, che la {doc}`sezione sui modelli di
riconoscimento </SpeechRecognition/modelli-asr>` costruisce da capo. In wav2vec
2.0 e in HuBERT, i due modelli che seguono, durante il fine-tuning lo stadio
convoluzionale resta congelato, mentre il Transformer si sblocca dopo un certo
numero di passi.

Il risultato empirico decisivo è la curva di efficienza dei dati, cioè
l'andamento dell'errore al variare del numero di etichette disponibili.
Partendo da un encoder pre-addestrato, l'errore di trascrizione sul compito a
valle crolla già con pochissime etichette, mentre un modello addestrato da zero
ne richiederebbe ordini di grandezza in più.

Il sondaggio lineare presuppone però una scelta che di solito non si dichiara:
*quale* strato si sonda. $F_\theta$ è una pila di strati, e ciascuno fornisce
una rappresentazione diversa. In wav2vec 2.0, ad esempio, gli ultimi strati
tornano a somigliare all'ingresso, perché l'obiettivo di pre-addestramento
chiede di riconoscere il segnale coperto, mentre l'informazione fonetica e
lessicale si concentra negli strati intermedi {cite}`pasad2021layer`. Per
questo motivo il protocollo di valutazione standard, SUPERB
{cite}`yang2021superb`, tiene congelato l'encoder e addestra, insieme alla
testa del compito, una somma pesata delle uscite di tutti gli strati: in questo
modo è il compito a scegliere la rappresentazione più adatta.

`````

## wav2vec 2.0: mascherare il suono

Il modello che ha reso questa idea pienamente convincente per il parlato è
**wav2vec 2.0**, proposto nel 2020 da Alexei Baevski e colleghi a Facebook AI,
il laboratorio che oggi si chiama Meta AI {cite}`baevski2020wav2vec`. Lo schema
riprende il «gioco della parola coperta» che nel testo ha decretato il successo
di BERT, cioè il *cloze test*, in cui si completa una frase a cui manca una
parola. Qui però a essere coperti sono brevi tratti di suono invece che parole
({numref}`fig-wav2vec-parte-coperta`).

```{figure} ../figures/wav2vec-parte-coperta.svg
:name: fig-wav2vec-parte-coperta
:alt: In alto una forma d'onda spezzata in pezzetti, con due pezzetti coperti da un rettangolo scuro con un punto interrogativo. In basso quattro unità dell'alfabeto sonoro come tessere di un test a risposta multipla, una giusta con la spunta e tre distrattori in grigio; una freccia scende dal pezzetto coperto alla fila delle unità.
:width: 100%

Il gioco della parte coperta: sotto la mascherina c'è una delle unità
dell'alfabeto sonoro, e il modello deve riconoscere quale, fra la giusta e i
distrattori.
```

`````{tab} Elementare

Torna il gioco della frase da completare. Se in «Il gatto nero salta sul ___»
copro l'ultima parola, tu indovini «muro» perché sai come funziona la lingua.
wav2vec 2.0 fa lo stesso gioco con il suono: prende una registrazione, ne copre
alcuni pezzetti e chiede al modello di indovinare che cosa c'era sotto.

Al modello si dà però un aiuto, perché ricostruire da zero il suono esatto
sarebbe un'impresa disperata. Davanti a sé ha un elenco di
pezzetti-tipo, una specie di alfabeto sonoro, e ciascun pezzetto-tipo si chiama
**unità**. Le lettere di questo alfabeto sono molto più fini di quelle di una
lingua: ognuna copre due centesimi di secondo, meno di quanto duri una vocale
pronunciata per intero, e quindi per dire una «a» ne servono parecchie di
seguito.

È il modello stesso a costruire l'elenco delle unità. Ma come può scriverlo, se
non sa ancora niente del suono? Nei primi tempi lo scrive male, e lo corregge
man mano che impara. Succede lo stesso a chi ascolta una lingua straniera:
all'inizio non sa quali suoni facciano differenza e lo scopre un po’ alla
volta, ma nel frattempo deve capire quello che sente con l'orecchio che ha.

Sotto ogni parte coperta c'è una di quelle unità, e il gioco consiste
nell'indovinare quale. Al modello si mostra l'unità giusta insieme a un
centinaio di unità sbagliate, i «distrattori», e il suo compito è soltanto
riconoscere quella giusta. È un test a risposta multipla, e per rispondere bene
il modello è costretto a capire com'è fatto il parlato.

Perché il gioco funzioni serve una regola: tutte le lettere di quell'alfabeto
vanno usate. Se il modello usasse soltanto tre lettere, attribuendole a
qualunque suono, la risposta giusta e le risposte sbagliate del test sarebbero
quasi sempre la stessa lettera, e da un test in cui le risposte sono tutte
uguali non si impara niente.

Dopo aver ascoltato in questo modo decine di migliaia di ore di audio senza
etichette, a wav2vec 2.0 bastano appena dieci minuti di registrazioni
trascritte per imparare a riconoscere il parlato con una qualità che, solo
pochi anni prima, richiedeva centinaia di ore.

Quel risultato, però, di solito si racconta solo a metà. Il modello che ha
imparato ad ascoltare non ci arriva da solo: accanto a lui lavora un secondo
modello, che non ascolta niente, conosce soltanto com'è fatta la lingua e
scarta le parole improbabili, e il risultato si deve a entrambi. [Ascoltare
montagne di
audio risolve il problema di quante trascrizioni servono, ma non insegna
l'italiano]{.pt-matita}.

`````

`````{tab} Superiore

L'architettura ha tre stadi. Un encoder convoluzionale $f$ trasforma la forma
d'onda grezza $\mathbf{x}$ in una sequenza di vettori latenti
$\mathbf{Z} = (\mathbf{z}_1, \dots, \mathbf{z}_T)$, uno ogni ~20 ms. Un
Transformer $g$ legge $\mathbf{Z}$, con alcuni tratti mascherati, e produce
rappresentazioni *contestuali* $\mathbf{C} = (\mathbf{c}_1, \dots,
\mathbf{c}_T)$: ogni $\mathbf{c}_t$ tiene conto dell'intera frase. In
parallelo, un modulo di quantizzazione sostituisce ogni $\mathbf{z}_t$ con una
voce di un dizionario appreso, detto *codebook*. Il metodo si chiama
**product quantization**: si usano due codebook da 320 voci ciascuno, e le due
voci scelte si concatenano. I due codebook sono piccoli, ma l'alfabeto che ne
risulta non lo è: le combinazioni possibili sono $320^2 = 102\,400$.

Il vettore concatenato passa poi per una trasformazione lineare, che lo porta
nello stesso spazio di $\mathbf{c}_t$: senza questo passaggio i due vettori non
sarebbero confrontabili. Il risultato è il bersaglio
discreto $\mathbf{q}_t$, e in questo modo il modello si dà un «alfabeto» finito
di unità di suono senza che nessuno debba definirlo a mano. Le voci di questo
alfabeto sono più corte dei fonemi: ce n'è una ogni 20 ms.

La scelta della voce non avviene come nei {doc}`codec
neurali </Audio/codec-neurali>`, dove si cerca la voce più vicina in distanza.
Qui $\mathbf{z}_t$ viene proiettato su una griglia di $G \times V$ logit, con
$G = 2$ gruppi e $V = 320$ voci per gruppo, e l'indice scelto in ciascun gruppo
è l’$\arg\max$ della **Gumbel-softmax** di quei logit, cioè della softmax dei
logit perturbati con rumore di Gumbel e divisi per una temperatura $\tau$.

A rendere stocastica la scelta è il rumore, non la temperatura: dividere per
$\tau > 0$ è una riscalatura monotòna, che non cambia l’$\arg\max$. $\tau$
agisce invece nel passaggio all'indietro, sul gradiente, e per questo
l'articolo la fa diminuire nel corso dell'addestramento: da 2 a 0,5 nella
versione base, e fino a 0,1 nella versione grande, a cui si riferiscono i
risultati discussi in seguito. La temperatura non entra però nel termine di
diversità, che spinge il modello a usare tutte le voci dei codebook: gli autori
lo calcolano sulla softmax dei soli logit, e dichiarano che lì non compaiono né
il rumore di Gumbel né la temperatura.

In formula, indicando con $l_{g,v}$ i logit del gruppo $g$ e con
$n_v = -\log(-\log u_v)$, $u_v \sim \mathcal{U}(0,1)$, il rumore di Gumbel, la
probabilità morbida è

$$
p_{g,v} = \frac{\exp\big((l_{g,v} + n_v)/\tau\big)}
{\sum_{k=1}^{V} \exp\big((l_{g,k} + n_k)/\tau\big)} .
$$

Nel passaggio in avanti si usa la voce $\arg\max_v p_{g,v}$, cioè un vettore
one-hot; nel passaggio all'indietro si propaga il gradiente delle $p_{g,v}$
morbide, come se il one-hot fosse la $p_{g,v}$ stessa. Questo accorgimento,
detto **straight-through**, rende derivabile una scelta discreta, ed è qui che
$\tau$ conta: più è bassa, più le $p_{g,v}$ morbide somigliano al one-hot che
sostituiscono.

L'obiettivo è **contrastivo**. Per ogni passo mascherato $t$, dato il vettore
contestuale $\mathbf{c}_t$, il modello deve riconoscere la vera unità
quantizzata $\mathbf{q}_t$ in un insieme $\mathcal{Q}_t$ che contiene
$\mathbf{q}_t$ e $K$ distrattori, estratti da altri passi mascherati.
Nell'articolo $K = 100$. Questa $K$ conta i distrattori, e non va confusa con
il numero $K$ di voci del codebook nella sezione sui codec. La perdita è

$$
\mathcal{L}_m = -\log
\frac{\exp\!\big(\mathrm{sim}(\mathbf{c}_t, \mathbf{q}_t)/\kappa\big)}
{\sum_{\tilde{\mathbf{q}}\,\in\,\mathcal{Q}_t}\exp\!\big(\mathrm{sim}(\mathbf{c}_t, \tilde{\mathbf{q}})/\kappa\big)}.
$$

È la perdita InfoNCE {cite}`oord2018representation`, la stessa
dell'apprendimento contrastivo sulle immagini in {doc}`Imparare a vedere senza
etichette </VisioneArtificiale/senza-etichette>` e della coppia immagine-testo
in {doc}`Un solo spazio per le immagini e le parole
</VisioneLinguaggio/allineare-due-spazi>`, con l'audio al posto delle immagini
e del testo. Qui $\mathrm{sim}(\mathbf{a},\mathbf{b})$ è la similarità del
coseno, già usata per gli embedding, e $\mathcal{Q}_t$ è l'insieme dei
candidati. La temperatura della perdita contrastiva si indica con $\kappa$,
come nell'articolo, che aveva già riservato $\tau$ alla Gumbel-softmax; altrove
la stessa temperatura si indica spesso con $\tau$, e le due si possono
confondere.
La perdita è il meno logaritmo di una softmax, e scende quando il modello
assegna a $\mathbf{q}_t$ la probabilità più alta.

Il nome InfoNCE unisce l'informazione mutua (*Info*) alla *noise-contrastive
estimation* (NCE), la tecnica su cui la perdita si basa. Con $N = K + 1$
candidati, e con i distrattori estratti indipendentemente dalla distribuzione
marginale, vale
$I(\mathbf{c}_t; \mathbf{q}_t) \ge \log N - \mathbb{E}[\mathcal{L}_m]$
{cite}`oord2018representation`, e quindi minimizzare $\mathcal{L}_m$ alza un
limite inferiore dell'informazione che il contesto porta sull'unità coperta.
In wav2vec 2.0 i distrattori sono presi dalla stessa frase, quindi non sono
estratti indipendentemente dalla distribuzione marginale, e il limite è solo
indicativo. Inoltre non può superare $\log N$, cioè
$\log 101 \approx 4{,}6$ nat con $K = 100$: aumentando i distrattori lo si
alza, ma il calcolo cresce.

Alla perdita contrastiva si affianca il termine di diversità, per una ragione
che l'articolo stesso indica: se il dizionario collassa su poche voci, il
bersaglio e i distrattori diventano la stessa cosa e il compito degenera. La
perdita completa è

$$
\mathcal{L} = \mathcal{L}_m + \alpha\,\mathcal{L}_d,
\qquad
\mathcal{L}_d = \frac{1}{GV}\sum_{g=1}^{G} -H(\bar{\mathbf{p}}_g)
= \frac{1}{GV}\sum_{g=1}^{G}\sum_{v=1}^{V} \bar{p}_{g,v}\log \bar{p}_{g,v},
$$

dove $\bar{\mathbf{p}}_g$ è la softmax dei logit del gruppo $g$ mediata sui
frame del batch, $H$ è l'entropia e $\alpha = 0{,}1$. Minimizzare
$\mathcal{L}_d$ equivale a massimizzare l'entropia dell'uso medio delle voci,
che raggiunge il massimo $\log V$ quando le $V$ voci sono scelte con la stessa
frequenza. La misura riguarda il batch, non il singolo frame: al singolo frame
si chiede una scelta netta, al batch nel suo insieme di usare tutte le voci.

Il mascheramento dipende da due soli parametri. Si estrae il $6{,}5\%$ dei
passi come punti d'inizio, e da ciascuno si copre un tratto di dieci passi
consecutivi, punto d'inizio compreso; i tratti possono sovrapporsi, e alla fine
risulta coperto circa il $49\%$ dei passi, in tratti lunghi in media $299$ ms.

Sul compito a valle, con una testa CTC addestrata su pochissime etichette, la
versione grande di wav2vec 2.0 raggiunge un **tasso di errore sulle parole**
(*word error rate*, in sigla WER) di $4{,}8/8{,}2$, in percentuale. Il WER è la
quota di parole da correggere nella trascrizione, una metrica che il capitolo
sullo Speech Recognition spiegherà da capo. I due numeri si riferiscono ai due
insiemi di test di LibriSpeech, *test-clean* e *test-other*; il secondo è il
più difficile, con registrazioni e accenti più ostici, e infatti l'errore è
quasi sempre più alto. Questi valori si ottengono usando 10 minuti di parlato
trascritto e 53.000 ore non etichettate, che vengono da un corpus di audiolibri
più grande di LibriSpeech {cite}`baevski2020wav2vec`.

Quel risultato è il più citato dell'articolo, e lo stesso abstract lo riporta
senza dire che viene da una decodifica con un modello di linguaggio
Transformer. Il solo modello acustico, nella stessa configurazione, si ferma a
$40{,}2/38{,}7$; il dato viene dalla tabella in appendice dell'articolo, che
isola il contributo della decodifica. A questo livello di errore le due misure
si invertono, e l'errore sul test pulito supera quello sul test difficile,
segno che il modello acustico preso isolatamente è inadeguato. Con un modello
di linguaggio a 4-grammi si passa a $6{,}6/10{,}3$, e solo con quello
Transformer si arriva a $4{,}8/8{,}2$. Dal solo modello acustico alla
decodifica con il Transformer l'errore si divide per otto sul test pulito e per
quasi cinque su quello difficile.

In definitiva, [il pre-addestramento risolve il problema delle etichette
acustiche, ma non sostituisce il modello di linguaggio]{.pt-matita}. Il capitolo
sullo Speech Recognition riprende questa distinzione quando elenca i
componenti di una pipeline di riconoscimento.

`````

Il nucleo del compito contrastivo si scrive in poche righe di NumPy, che
rispondono a una domanda semplice: il modello punta sull'unità giusta o su uno
dei distrattori? Ogni candidato è un vettore, e va confrontato con il vettore
contestuale $\mathbf{c}$, cioè con la rappresentazione che il modello ha
costruito per il tratto coperto. Per misurare quanto i due vettori si
somigliano si usa la similarità del coseno, che in {doc}`Rappresentare
il testo </NaturalLanguageProcessing/rappresentare-testo>` serviva a
confrontare due parole: vale 1 quando i due vettori puntano nella stessa
direzione, 0 quando sono perpendicolari e $-1$ quando puntano in versi opposti.

I candidati sono cinque, l'unità giusta e quattro distrattori. I loro
punteggi, divisi per la temperatura $\kappa$ (un numero che rende la scelta
tanto più netta quanto più è basso), passano poi per una softmax, che li
trasforma con l'esponenziale in numeri positivi e li divide per la loro somma,
così che sommino a uno. Il risultato si legge come la fiducia che il modello
assegna a ciascun candidato, e il meno logaritmo della fiducia assegnata al
candidato giusto è la perdita $\mathcal{L}_m$, calcolata qui per un passo solo.

```python
import numpy as np

rng = np.random.default_rng(0)
d = 8  # quante componenti ha ogni vettore (nei modelli veri sono centinaia)

# c: quello che il modello si e' fatto in mente del pezzetto COPERTO.
# In un modello ben addestrato e' vicino all'unita' giusta e lontano dai
# distrattori.
c = rng.standard_normal(d)

# q_true: l'unita' corretta (qui una versione "vicina" a c); i distrattori
# sono unita' pescate da altri pezzetti coperti della stessa frase.
q_true = c + 0.3 * rng.standard_normal(d)
q_dist = rng.standard_normal((4, d))
candidati = np.vstack([q_true, q_dist])      # (5, d): il vero piu' 4 distrattori

def coseno(a, B):                            # coseno tra a e ogni riga di B
    a = a / np.linalg.norm(a)
    B = B / np.linalg.norm(B, axis=1, keepdims=True)
    return B @ a

kappa = 0.1                                  # "temperatura": piu' e' bassa,
                                             # piu' la scelta esce netta
punteggi = coseno(c, candidati) / kappa
prob = np.exp(punteggi - punteggi.max())
prob /= prob.sum()                           # softmax: i punteggi riscalati
                                             # cosi' che sommino a uno
L_m = -np.log(prob[0])                       # la perdita contrastiva

print("prob. per candidato:", prob.round(3))
print("scelto:", int(prob.argmax()), "(0 = unita' giusta)")
print("perdita L_m:", round(float(L_m), 3))
```

```text
prob. per candidato: [0.672 0.    0.    0.271 0.056]
scelto: 0 (0 = unita' giusta)
perdita L_m: 0.398
```

L'unità giusta vince, ma con un margine stretto: riceve due terzi della
probabilità, mentre un distrattore estratto a caso ne riceve un quarto. La
perdita vale $0{,}398$, contro il $\log 5 \approx 1{,}609$ di un modello che
scegliesse a caso fra cinque candidati. Il margine è stretto per una ragione
precisa: in questo esempio i vettori hanno soltanto otto componenti.

Se due vettori hanno lunghezza uno, il loro coseno è la somma dei prodotti fra
le componenti corrispondenti. Quando i vettori sono estratti a caso, quei
prodotti sono positivi o negativi a caso e tendono a compensarsi, tanto meglio
quanto più sono numerosi. Con $d$ componenti, il coseno di due vettori
indipendenti ha media zero e uno scarto tipico di $1/\sqrt{d}$, come si vede
estraendo diecimila coppie di vettori:

```python
# continua dal blocco precedente: quanto si somigliano due vettori a caso
for dim in (8, 500):
    A = rng.standard_normal((10_000, dim))
    B = rng.standard_normal((10_000, dim))
    cos = (A * B).sum(axis=1) / (np.linalg.norm(A, axis=1)
                                 * np.linalg.norm(B, axis=1))
    print(f"d = {dim:>3}: coseno medio {cos.mean():+.3f}, "
          f"scarto tipico {cos.std():.3f}, 1/sqrt(d) {1 / np.sqrt(dim):.3f}")
```

```text
d =   8: coseno medio -0.002, scarto tipico 0.354, 1/sqrt(d) 0.354
d = 500: coseno medio +0.001, scarto tipico 0.045, 1/sqrt(d) 0.045
```

Con otto componenti il coseno di due vettori casuali si allontana da zero di
circa $0{,}35$, in più o in meno, e quindi un distrattore estratto a caso può
trovarsi molto vicino al bersaglio. Con cinquecento componenti lo scarto
scende a $0{,}045$, e un distrattore qualunque si distinguerebbe senza fatica.
Il compito vero resta difficile per un'altra ragione: i distrattori sono unità
estratte da altri punti coperti della *stessa* frase, cioè suoni affini a
quello da indovinare, e sono cento, non quattro.

## HuBERT: darsi le etichette da soli

Il metodo di wav2vec 2.0 funziona, ma dipende da un elemento delicato: le unità
fra cui il modello deve riconoscere quella giusta sono prodotte da un
quantizzatore che si addestra insieme al resto del modello. Se il dizionario
delle unità, il *codebook*, si riduce a poche voci, bersaglio e distrattori
coincidono e il compito diventa banale. Una penalità apposita, il termine di
diversità, lo impedisce, ma l'equilibrio va mantenuto mentre il dizionario
continua a cambiare.

Nel 2021 Wei-Ning Hsu e colleghi, sempre a Facebook AI, propongono
**HuBERT** (*Hidden-Unit BERT*) {cite}`hsu2021hubert`, che fissa i bersagli
prima dell'addestramento. Lo aveva già fatto DiscreteBERT, con le unità di un
quantizzatore pre-addestrato {cite}`baevski2020effectiveness`; HuBERT cambia
anche l'origine dei bersagli: il modello si costruisce da sé delle
**pseudo-etichette**, raggruppando le feature dell'audio, e impara a predirle
sui tratti coperti, come BERT predice la parola mascherata. Il ciclo completo,
con i numeri delle due passate, è nella {numref}`fig-anello-hubert`.

```{figure} ../figures/anello-hubert.svg
:name: fig-anello-hubert
:alt: "L'anello di HuBERT in cinque riquadri in fila: audio senza etichette; feature, che alla prima passata sono gli MFCC e alla seconda le uscite del sesto strato del modello; k-means, cento gruppi alla prima passata e cinquecento alla seconda; pseudo-etichette, una per frame ogni venti millesimi di secondo; il modello, che indovina quelle coperte. Una freccia curva torna dall'ultimo riquadro al secondo: le rappresentazioni che il modello ha imparato diventano le feature della passata dopo, e i gruppi si rifanno su quelle."
:width: 100%

L'anello si morde la coda e, girando, migliora. La prima volta i gruppi si
fanno su misure grezze del suono e vengono come vengono; addestrato su quelle
etichette, il modello si costruisce rappresentazioni migliori, e su quelle i
gruppi si rifanno più fini. Il cerchio si percorre due volte, e una terza per i
modelli più grandi.
```

`````{tab} Elementare

Come si scrive una lingua che non ha un alfabeto? Te ne inventi uno
provvisorio. Raggruppi i suoni che ti sembrano simili e dai a ogni gruppo un
simbolo («suono numero 1», «suono numero 2»): sono etichette rozze, inventate
da te. Poi fai il solito gioco della parola coperta: nascondi alcuni tratti di
audio e ti alleni a indovinare *quale simbolo* c'era sotto. Il vantaggio
arriva dopo, quando ti sei fatto l'orecchio: a quel punto sai raggruppare i
suoni meglio di come facevi all'inizio, e allora rifai l'alfabeto con i gruppi
nuovi e ricominci il gioco.

L'alfabeto non deve essere giusto: deve essere **coerente**, cioè dare lo
stesso simbolo a suoni simili. Se la stessa «sss» finisse a caso ora sotto un
simbolo ora sotto un altro, ti alleneresti a indovinare qualcosa di
imprevedibile, e non impareresti niente. Se invece i gruppi sono stabili,
[indovinare il simbolo coperto costringe a capire com'è fatto il
suono]{.pt-matita}, anche se i simboli sono un'invenzione tua.

`````

`````{tab} Superiore

HuBERT alterna due passi. **Passo di clustering** (fuori linea): si estraggono
feature dall'audio e si raggruppano con un semplice k-means. Si ottiene così,
per ogni frame (una posizione della finestra che scorre sul segnale),
un'etichetta discreta $u_t \in \{1, \dots, C\}$, detta «unità nascosta», dove
$C$ è il numero di cluster e coincide con l'intero inventario discreto.

Questa lettera viene dall'articolo, e distingue l'inventario totale dalla $V$
di wav2vec 2.0, che indica le voci di *uno* solo dei codebook: lì l'inventario
totale è il prodotto dei due codebook, con oltre centomila combinazioni,
mentre qui coincide con il solo $C$. Inoltre $u_t$ è un indice intero di
gruppo, e non va confuso con il vettore reale $\mathbf{z}_t$ di wav2vec 2.0,
che è l'uscita dell'encoder, cioè l'ingresso della quantizzazione e non il
bersaglio. Il bersaglio di wav2vec 2.0 è $\mathbf{q}_t$, anch'esso discreto, e
la differenza fra i due metodi sta in chi lo fissa e quando: là un
quantizzatore addestrato insieme al modello, qui un k-means rifatto fuori
linea.

Nella prima iterazione le feature sono 39 coefficienti per frame, cioè i 13
MFCC con le loro derivate prime e seconde, raggruppati in cento cluster. Nella
seconda le feature sono le uscite del sesto strato del Transformer addestrato
nella prima iterazione, raggruppate in cinquecento cluster. Le versioni LARGE e
X-LARGE non ripartono da zero: i loro bersagli si ottengono raggruppando le
uscite del nono strato del modello BASE di seconda iterazione, e sono quindi,
a tutti gli effetti, una terza iterazione.

**Passo di predizione mascherata**: si sceglie come inizio di un tratto
l’8 % dei frame e si coprono dieci frame a partire da ciascun inizio, con lo
stesso schema di wav2vec 2.0 ma con un'altra proporzione. Sull'insieme $M$ dei
frame mascherati si addestra poi il modello, come BERT, a predire le
pseudo-etichette:

$$
\mathcal{L} = -\sum_{t \,\in\, M} \log\, p_\theta\!\left(u_t \mid \tilde{\mathbf{X}}, t\right),
$$

dove $\tilde{\mathbf{X}}$ è la sequenza di frame con i tratti mascherati, $u_t$
è l'unità nascosta assegnata dal k-means al frame $t$ e $p_\theta$ è la
distribuzione, prodotta dal modello, sulle $C$ unità del dizionario. Limitare
la somma ai soli frame mascherati è una scelta importante del lavoro, non una
semplificazione di comodo: la forma generale della perdita pesa anche i frame
scoperti, e gli autori mostrano sperimentalmente che considerare soltanto
quelli mascherati è decisivo quando le unità di partenza sono rozze; con unità
migliori il vantaggio si riduce. L'obiettivo è una normale cross-entropia su un
problema di classificazione, senza distrattori e senza termine contrastivo. La
similarità del coseno e la temperatura, però, compaiono anche qui, perché
$p_\theta$ confronta l'uscita del modello con vettori appresi, uno per ciascuna
unità.

Il metodo funziona anche partendo da etichette rozze, perché conta la
*coerenza* del clustering e non la sua correttezza: se il k-means assegna lo
stesso simbolo a frame acusticamente simili, [predire quel simbolo costringe il
modello a rappresentare la struttura del segnale]{.pt-matita}. L'iterazione
chiude il cerchio: rappresentazioni migliori $\to$ cluster migliori $\to$
bersagli migliori.

A parità di condizioni, nei regimi a basse risorse su LibriSpeech, HuBERT
raggiunge le prestazioni di wav2vec 2.0. Con dieci minuti di etichette ottiene
$4{,}7/7{,}6$ contro $4{,}8/8{,}2$, cioè un decimo di punto in meno sul test
pulito e sei decimi in meno su quello difficile; con cento ore di etichette gli
autori stessi dichiarano due casi in cui resta indietro di un decimo. I
miglioramenti decisivi arrivano con il modello da un miliardo di parametri,
grazie alla scala molto maggiore {cite}`hsu2021hubert`.

`````

I due modelli si somigliano più di quanto sembri. L'architettura e il principio
sono gli stessi: si coprono alcuni tratti di audio e si costringe il modello a
risalire al contenuto coperto. Cambia il bersaglio, cioè che cosa si chiede al
modello di indovinare. wav2vec 2.0 gli chiede di riconoscere l'unità giusta
in mezzo ai distrattori, come in un test a crocette; HuBERT gli chiede di dire
a quale gruppo appartiene il tratto coperto, scegliendo fra le pseudo-etichette
prodotte dal raggruppamento.

Cambia anche *quando* il bersaglio viene deciso. wav2vec 2.0 costruisce i
bersagli nello stesso addestramento in cui impara a indovinarli, e quindi il
dizionario delle unità cambia mentre il modello lo usa. HuBERT invece prepara
i bersagli a parte, prima di cominciare, e li ricalcola solo fra una passata e
l'altra: durante l'addestramento restano fissi.

## A cosa servono

Le rappresentazioni apprese in questo modo sono il punto di partenza di molti
sistemi di riconoscimento vocale, in sigla **ASR** (*automatic speech
recognition*), a cui è dedicato il capitolo sullo Speech Recognition. Sono
utili soprattutto dove le trascrizioni scarseggiano: per una lingua parlata da
poche persone, per un dialetto, per un ambito specialistico in cui nessuno ha
mai raccolto registrazioni annotate.

In pratica si parte da un encoder che ha ascoltato decine di migliaia di ore di
audio senza etichette, e lo si rifinisce sulle poche ore trascritte che
esistono. Con un'ora sola di trascrizioni wav2vec 2.0 supera il miglior
risultato ottenuto fino ad allora con cento ore, e con dieci minuti, aiutato da
un modello di linguaggio, arriva al $4{,}8\%$ di parole sbagliate sul test
pulito {cite}`baevski2020wav2vec`. Il capitolo sull'ASR mostra come le
rappresentazioni diventano parole, e quel passaggio non fa che rifinire ciò che
il pre-addestramento ha già preparato.

Con una testa leggera sopra, gli stessi encoder servono anche a identificare
chi parla, a riconoscere un'emozione o l'intenzione di una richiesta: sono
alcuni dei compiti su cui li mette alla prova SUPERB, il protocollo di
valutazione standard per questi modelli {cite}`yang2021superb`. Per l'audio
generale, però, non bastano, perché wav2vec 2.0 e HuBERT hanno ascoltato
audiolibri, e il loro alfabeto di unità è costruito per il parlato. Lo
osservano anche gli autori di BEATs, un modello addestrato proprio sull'audio
generale: un tokenizzatore pensato per estrarre fonemi dalla voce non si
applica così com'è all'audio generale, pieno di eventi e di suoni d'ambiente
{cite}`chen2023beats`.

Due sviluppi successivi di HuBERT mostrano come il metodo si estende.
**WavLM** {cite}`chen2022wavlm` mantiene lo stesso tipo di bersaglio, ma
all'ingresso sovrappone all'enunciato un rumore o un secondo enunciato, e
chiede di predire le unità di quello principale: in questo modo il modello
impara a distinguere chi parla da ciò che gli sta intorno. Addestrato su
94.000 ore, al momento della pubblicazione ha ottenuto i risultati migliori su
SUPERB.

**BEATs** porta lo schema all'audio generale. Divide lo spettrogramma in
tessere e ne copre tre su quattro; il suo bersaglio non viene da un k-means
sugli MFCC ma da un *tokenizzatore acustico* che si addestra a sua volta, per
distillazione dal modello dell'iterazione precedente. Su AudioSet raggiunge
una mAP di $0{,}486$ con un modello solo (2023), sopra lo $0{,}459$ dell'AST
di {doc}`Riconoscere i suoni
</Audio/classificazione-audio>`; quel risultato però si ottiene usando,
nell'ultima iterazione, un tokenizzatore distillato da un modello già rifinito
con le etichette di AudioSet. Senza etichette in nessun punto della catena,
BEATs si ferma a $0{,}480$.

Le unità discrete di questi modelli servono come punto di partenza anche per
la generazione: AudioLM, nella sezione {doc}`Generare suono e musica
</Audio/generazione-audio>`, ne usa una variante per tenere la struttura di una
frase o di un brano. Sono però unità costruite per *capire*: per ricostruire il
suono serve un altro alfabeto, quello dei {doc}`codec
neurali </Audio/codec-neurali>`.

Queste rappresentazioni codificano soprattutto il contenuto acustico e
fonetico del segnale: quali suoni ci sono, in che ordine e con quale timbro. È
ciò che l'obiettivo di pre-addestramento premia, perché per indovinare
un'unità coperta non serve capire che cosa voglia dire la frase.

Il significato, comunque, non resta escluso del tutto. Fra i compiti di SUPERB
ce ne sono anche di semantici, come riconoscere l'intenzione di una richiesta
o estrarne i dati, e con una testa addestrata sopra gli encoder svolgono anche
quelli; le analisi strato per strato, inoltre, trovano informazione sulle
parole negli strati intermedi {cite}`pasad2021layer`. Questo significato,
però, va estratto con delle
etichette o affidato a un modello di linguaggio: il pre-addestramento garantisce
l'orecchio. L'ironia di una frase, ad esempio, dipende dal contesto e dal modo
in cui la si pronuncia, e non è detto che sia contenuta in una rappresentazione
addestrata a indovinare suoni. [Il pre-addestramento audio risolve il problema
delle etichette, ma non quello della comprensione]{.pt-matita}.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Trascrivere l'audio è un lavoro lungo e costoso, mentre l'audio non
  trascritto è disponibile in grande quantità. Un modello può imparare com'è
  fatto il suono senza istruzioni, come il bambino che sente la lingua prima di
  saperla scrivere, e solo dopo imparare il compito vero con poche ore di
  esempi corretti.
- Ciò che il modello impara è una rappresentazione: il gruppo di numeri con
  cui descrive un pezzetto di suono, costruito in modo che pezzetti simili
  finiscano vicini.
- wav2vec 2.0 fa il gioco della parola coperta: nasconde alcuni tratti di
  audio e chiede di riconoscere l'unità giusta in mezzo a un centinaio di
  distrattori, come in un test a crocette. Con un'ora sola di parlato
  trascritto fa meglio di quanto prima si otteneva con cento ore; con dieci
  minuti, se lo aiuta un modello che conosce la lingua, sbaglia meno di cinque
  parole su cento sulle registrazioni pulite.
- HuBERT cambia gioco: si inventa un alfabeto provvisorio raggruppando i
  suoni che si somigliano, poi si allena a indovinare *quale simbolo* stava
  sotto la parte coperta, e di tanto in tanto rifà l'alfabeto meglio di prima.
  L'alfabeto non deve essere giusto, deve essere coerente.
- Questi modelli hanno ascoltato voci, e il loro alfabeto è costruito per il
  parlato: per un cane che abbaia o un vetro che si rompe servono modelli
  addestrati su ogni genere di suono.
- Il gioco della parte coperta premia l'orecchio, non il senso: per cogliere il
  significato di una frase, o per capire se è ironica, servono altre etichette,
  o un modello che conosca la lingua.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Etichettare l'audio è costoso, ma l'audio non etichettato è abbondante:
  l'apprendimento auto-supervisionato impara la struttura del suono senza
  etichette (pre-addestramento), poi si rifinisce sul compito vero con poche
  etichette (fine-tuning); è lo stesso salto che nel testo porta da word2vec a
  BERT.
- wav2vec 2.0 {cite}`baevski2020wav2vec`: un encoder convoluzionale seguito da
  un Transformer; i latenti sono quantizzati in unità discrete e, mascherando
  parti del segnale, il modello impara con un obiettivo contrastivo a
  riconoscere l'unità giusta fra i distrattori (il *cloze test* del suono).
  L'unità si sceglie con una Gumbel-softmax sui logit, non cercando la voce
  del codebook più vicina in distanza. Con 10 minuti di etichette raggiunge un
  WER di $4{,}8/8{,}2$ su LibriSpeech, ma decodificando con un modello di
  linguaggio Transformer: il solo modello acustico si ferma intorno al 40 %.
- HuBERT {cite}`hsu2021hubert`: nessun obiettivo contrastivo, ma
  pseudo-etichette fissate fuori linea, come già in DiscreteBERT, ricavate con
  un k-means (le «unità nascoste» del nome) e predette sui frame mascherati; le
  iterazioni successive raffinano i cluster. Conta la *coerenza* dei bersagli,
  non la loro correttezza.
- I due modelli condividono l'architettura e differiscono nel bersaglio:
  riconoscere un'unità (obiettivo contrastivo) contro predire una classe
  (*masked prediction*).
- Sono il punto di partenza dell'ASR a basse risorse e, con una testa
  leggera, dei compiti sul parlante, sull'emozione e sull'intenzione (SUPERB).
  Per l'audio generale servono modelli addestrati su audio generale: BEATs,
  con un tokenizzatore acustico appreso, raggiunge una mAP di $0{,}486$ su
  AudioSet (2023), e di $0{,}480$ senza etichette in nessun punto della catena.
- Codificano soprattutto il contenuto acustico e fonetico. Il risultato del
  sondaggio lineare dipende dallo strato sondato (SUPERB addestra una somma
  pesata degli strati), e i compiti semantici richiedono una testa addestrata
  o un modello di linguaggio.
```

`````

Le unità di wav2vec 2.0 e di HuBERT servono a capire il suono, e da un'unità
non si risale all'onda. La sezione sui
{doc}`codec neurali </Audio/codec-neurali>` costruisce un alfabeto pensato per
lo scopo opposto, cioè per ricostruire il suono a partire da pochi simboli, e
su quell'alfabeto si potrà generare suono nuovo.
